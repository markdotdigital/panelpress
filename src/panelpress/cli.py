"""CLI entrypoint for PanelPress server."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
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


def build_mcp_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panelpress mcp",
        description="Run the PanelPress MCP stdio server for AI coding and creative agents.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional base URL of a running PanelPress server (e.g. http://127.0.0.1:8090). "
        "When omitted, boots an embedded in-process studio.",
    )
    parser.add_argument("--config", default=None, help="Path to studio.yaml (embedded mode)")
    parser.add_argument(
        "--local-config", default=None, help="Path to studio.local.yaml (embedded mode)"
    )
    parser.add_argument(
        "--projects-dir", default=None, help="Path to projects directory (embedded mode)"
    )
    return parser


def build_study_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panelpress study-library",
        description="Analyze local .cbz/.pdf comic volumes for abstract craft & layout patterns.",
    )
    parser.add_argument("input", help="Path to a .cbz/.pdf file or directory of comic archives")
    parser.add_argument("--tradition", default="general", help="Tradition/genre tag for summary stats")
    parser.add_argument("--out-dir", required=True, help="Directory for JSONL checkpoints and summary YAML/JSON")
    parser.add_argument("--vlm-endpoint", default=None, help="Optional OpenAI-compatible VLM base URL")
    parser.add_argument("--vlm-model", default=None, help="Optional VLM model name")
    parser.add_argument("--vlm-samples", type=int, default=10, help="Stratified VLM pages per volume")
    parser.add_argument("--skip-front", type=int, default=4, help="Front-matter pages to skip")
    parser.add_argument("--skip-back", type=int, default=4, help="Back-matter pages to skip")
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Disable TLS cert verification for self-signed local tailnet endpoints",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "diffusers-worker":
        from panelpress.diffusers_worker import run_diffusers_worker

        return run_diffusers_worker(argv_list[1:])
    if argv_list and argv_list[0] == "mcp":
        mcp_args = build_mcp_parser().parse_args(argv_list[1:])
        from panelpress.mcp_server import run_mcp_stdio

        return run_mcp_stdio(
            url=mcp_args.url,
            config_path=mcp_args.config,
            local_config_path=mcp_args.local_config,
            projects_dir=mcp_args.projects_dir,
        )
    if argv_list and argv_list[0] == "study-library":
        from pathlib import Path

        from panelpress.craft_study import distill_study_results, study_local_volume

        s_args = build_study_parser().parse_args(argv_list[1:])
        in_path = Path(s_args.input).expanduser().resolve()
        out_dir = Path(s_args.out_dir).expanduser().resolve()
        cv_jsonl = out_dir / "cv_pages.jsonl"
        vlm_jsonl = out_dir / "vlm_pages.jsonl"
        targets = (
            [in_path]
            if in_path.is_file()
            else sorted(
                p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in {".cbz", ".pdf"}
            )
        )
        results = []
        for t in targets:
            res = study_local_volume(
                t,
                tradition=s_args.tradition,
                cv_jsonl=cv_jsonl,
                vlm_jsonl=vlm_jsonl if (s_args.vlm_endpoint and s_args.vlm_model) else None,
                endpoint=s_args.vlm_endpoint,
                model=s_args.vlm_model,
                api_key=os.environ.get("OPENAI_API_KEY") or None,
                max_vlm_samples=s_args.vlm_samples,
                skip_front=s_args.skip_front,
                skip_back=s_args.skip_back,
                insecure_tls=s_args.insecure_tls,
            )
            results.append(res)
            print(json.dumps(res), flush=True)
        summary = distill_study_results(
            cv_jsonl,
            vlm_jsonl if vlm_jsonl.is_file() else None,
            out_summary_json=out_dir / "summary.json",
            out_yaml=out_dir / "craft_recipes.local.yaml",
        )
        print(json.dumps({"ok": True, "volumes": len(results), "summary": summary}), flush=True)
        return 0

    parser = build_parser()
    args = parser.parse_args(argv_list)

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

    enabled_summary = [
        f"{e.id} ({e.adapter}{' @ ' + e.endpoint if e.endpoint else ''})"
        for e in cfg.engines
        if e.enabled
    ]
    print(
        f"[panelpress] v{__version__} listening on http://{host}:{port} | "
        f"projects_dir={cfg.server.projects_dir} | enabled_engines={', '.join(enabled_summary) or 'none'}",
        file=sys.stderr,
        flush=True,
    )

    def _warm_engine_probes() -> None:
        registry = app.state.engine_registry
        for eng in cfg.engines:
            if eng.enabled and eng.adapter != "blueprint":
                try:
                    registry.probe(eng)
                except Exception:
                    pass

    threading.Thread(target=_warm_engine_probes, name="panelpress-startup-probe", daemon=True).start()

    uvicorn.run(app, host=host, port=port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
