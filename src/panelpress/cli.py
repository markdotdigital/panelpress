"""CLI entrypoint for PanelPress server."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

import uvicorn

from panelpress import __version__
from panelpress.app import create_app
from panelpress.compositor.fonts import get_comic_font, list_bundled_fonts
from panelpress.config import ConfigManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panelpress",
        description="Run the PanelPress comic & manga production studio server.",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from studio.yaml or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from studio.yaml or 8090)")
    parser.add_argument("--config", default=None, help="Path to studio.yaml")
    parser.add_argument("--local-config", default=None, help="Path to studio.local.yaml")
    parser.add_argument("--projects-dir", default=None, help="Path to projects storage directory")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    parser.add_argument(
        "--selfcheck",
        action="store_true",
        help="Verify offline config and bundled fonts without starting the server or touching network.",
    )
    return parser


def _run_selfcheck(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager(
        config_path=args.config,
        local_config_path=args.local_config,
        projects_dir_override=args.projects_dir,
    )
    cfg = cfg_mgr.load()
    fonts = list_bundled_fonts()
    _ = get_comic_font(16, bold=True)
    print(
        json.dumps(
            {
                "ok": True,
                "version": __version__,
                "fonts": len(fonts),
                "engines": len(cfg.engines),
            }
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config:
        os.environ["PANELPRESS_CONFIG"] = args.config
    if args.local_config:
        os.environ["PANELPRESS_LOCAL_CONFIG"] = args.local_config
    if args.projects_dir:
        os.environ["PANELPRESS_PROJECTS_DIR"] = args.projects_dir
    if args.host:
        os.environ["PANELPRESS_HOST"] = args.host
    if args.port is not None:
        os.environ["PANELPRESS_PORT"] = str(args.port)

    if args.selfcheck:
        return _run_selfcheck(args)

    app = create_app(
        config_path=args.config,
        local_config_path=args.local_config,
        projects_dir=args.projects_dir,
    )
    cfg = app.state.config_manager.load()

    host = args.host or cfg.server.host
    port = args.port if args.port is not None else cfg.server.port

    uvicorn.run(app, host=host, port=port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
