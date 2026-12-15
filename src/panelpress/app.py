"""FastAPI application factory for PanelPress."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from panelpress import __version__
from panelpress.adapters.registry import EngineRegistry
from panelpress.api import engines, health, projects
from panelpress.config import ConfigManager
from panelpress.json_utils import sanitize_for_json, validation_error_detail
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.sse import SSEBus
from panelpress.telemetry import install_access_log_filter

STATIC_DIR = Path(__file__).resolve().parent / "static"
_sanitize_for_json = sanitize_for_json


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
    install_access_log_filter()

    project_store = ProjectStore(cfg.server.projects_dir)
    sse_bus = SSEBus()
    approval_state_path = config_manager.local_path.parent / "approvals.json"
    engine_registry = EngineRegistry(approval_state_path=approval_state_path)

    from panelpress.chapter_runner import ChapterProductionManager
    from panelpress.render_service import RenderService

    render_service = RenderService(
        config_manager=config_manager,
        project_store=project_store,
        sse_bus=sse_bus,
        engine_registry=engine_registry,
    )
    chapter_manager = ChapterProductionManager(
        config_manager=config_manager,
        project_store=project_store,
        sse_bus=sse_bus,
        engine_registry=engine_registry,
        render_service=render_service,
    )

    app = FastAPI(
        title="PanelPress",
        version=__version__,
        description="Mobile-first, OSS-clean comic & manga production studio",
    )
    app.state.config_manager = config_manager
    app.state.project_store = project_store
    app.state.sse_bus = sse_bus
    app.state.engine_registry = engine_registry
    app.state.render_service = render_service
    app.state.chapter_manager = chapter_manager

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError | ValidationError
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": validation_error_detail(exc)},
        )

    app.include_router(health.router)
    app.include_router(engines.router)
    app.include_router(projects.router)

    # Optional M2 & M3 extension routers
    for optional_mod in (
        "panelpress.api.pages_export",
        "panelpress.api.slots_render",
        "panelpress.api.audio",
        "panelpress.api.chapters",
        "panelpress.api.mcp",
    ):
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
        if (
            full_path.startswith("api/")
            or full_path == "api"
            or full_path.startswith("mcp/")
            or full_path == "mcp"
        ):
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
