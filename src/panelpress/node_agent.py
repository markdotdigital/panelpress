"""
Optional clean-room companion node agent for remote Draw Things workstations.

Run on a GPU workstation alongside Draw Things (GUI app or headless `gRPCServerCLI`):
    python -m panelpress.node_agent --port 7865 --models-dir ~/DrawThings/Models
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import shlex
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field


class NodeDownloadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=240)
    url: str = Field(min_length=8)
    sha256: str | None = None


class NodeLoadRequest(BaseModel):
    model: str = Field(min_length=1, max_length=240)


class NodeUnloadRequest(BaseModel):
    reason: str | None = None


def _validate_safe_filename(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if (
        not cleaned
        or len(cleaned) > 240
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or any(ord(ch) < 32 for ch in cleaned)
    ):
        raise ValueError(f"Unsafe model filename: {raw!r}")
    if not (
        cleaned.endswith(".ckpt")
        or cleaned.endswith(".ckpt-tensordata")
        or cleaned.endswith(".safetensors")
    ):
        raise ValueError(
            "Filename must end with .ckpt, .ckpt-tensordata, or .safetensors"
        )
    return cleaned


def _validate_url(url: str) -> str:
    parsed = urllib.parse.urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return str(url).strip()
    if scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return str(url).strip()
    raise ValueError(f"URL must use https:// (or localhost http://), got {url!r}")


def create_node_agent_app(
    *,
    models_dir: Path | str,
    drawthings_http_url: str = "http://127.0.0.1:7860",
    restart_cmd: str | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    root_dir = Path(models_dir).expanduser().resolve()
    root_dir.mkdir(parents=True, exist_ok=True)
    dt_http = drawthings_http_url.rstrip("/")
    eff_token = (
        auth_token
        if auth_token is not None
        else (os.environ.get("PANELPRESS_NODE_AGENT_TOKEN") or "").strip() or None
    )
    eff_restart = (
        restart_cmd
        if restart_cmd is not None
        else (os.environ.get("PANELPRESS_DRAWTHINGS_RESTART_CMD") or "").strip() or None
    )

    def _require_auth(authorization: str | None = Header(default=None)) -> None:
        if not eff_token:
            return
        expected = f"Bearer {eff_token}"
        if not authorization or not hmac.compare_digest(authorization.strip(), expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing node agent bearer token",
            )

    app = FastAPI(title="PanelPress Node Agent", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "models_dir": str(root_dir),
            "grpc_restart_cmd_configured": bool(eff_restart),
        }

    @app.get("/models/list", dependencies=[Depends(_require_auth)])
    def list_models() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for entry in sorted(root_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if not (low.endswith(".ckpt") or low.endswith(".safetensors")):
                continue
            stat = entry.stat()
            items.append(
                {
                    "file": entry.name,
                    "size_bytes": stat.st_size,
                    "mtime": int(stat.st_mtime),
                }
            )
        return {"ok": True, "models_dir": str(root_dir), "models": items}

    @app.post("/models/download", dependencies=[Depends(_require_auth)])
    def download_model(body: NodeDownloadRequest) -> dict[str, Any]:
        try:
            fname = _validate_safe_filename(body.filename)
            dl_url = _validate_url(body.url)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc

        dest = (root_dir / fname).resolve()
        if not dest.is_relative_to(root_dir):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Resolved destination escapes models_dir",
            )

        tmp_path: Path | None = None
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            req = urllib.request.Request(dl_url, headers={"User-Agent": "PanelPress-NodeAgent/1.0"})
            with urllib.request.urlopen(req, timeout=1800.0) as resp:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=root_dir,
                    prefix=f".{fname}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    while True:
                        blk = resp.read(1024 * 1024)
                        if not blk:
                            break
                        fh.write(blk)
                        hasher.update(blk)
                        total_bytes += len(blk)
                    fh.flush()
                    os.fsync(fh.fileno())
            digest_hex = hasher.hexdigest().lower()
            if body.sha256:
                expected_hex = body.sha256.strip().lower()
                if digest_hex != expected_hex:
                    raise ValueError(
                        f"SHA-256 mismatch: expected {expected_hex}, got {digest_hex}"
                    )
            os.replace(tmp_path, dest)
            tmp_path = None
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Model download failed: {exc}",
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return {
            "ok": True,
            "file": fname,
            "path": str(dest),
            "bytes": total_bytes,
            "sha256": digest_hex,
        }

    @app.post("/models/load", dependencies=[Depends(_require_auth)])
    def load_model(body: NodeLoadRequest) -> dict[str, Any]:
        try:
            fname = _validate_safe_filename(body.model)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc

        target = (root_dir / fname).resolve()
        if not target.is_relative_to(root_dir) or not target.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model {fname!r} is not installed in {root_dir}",
            )
        mode = "verified_on_disk"
        try:
            req = urllib.request.Request(
                f"{dt_http}/sdapi/v1/options",
                data=json.dumps({"sd_model_checkpoint": fname, "model": fname}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8.0):
                mode = "http_preloaded"
        except Exception:
            pass
        return {"ok": True, "model": fname, "mode": mode}

    @app.post("/models/unload", dependencies=[Depends(_require_auth)])
    def unload_model(body: NodeUnloadRequest | None = None) -> dict[str, Any]:
        del body
        try:
            req = urllib.request.Request(
                f"{dt_http}/sdapi/v1/unload-checkpoint",
                data=b"{}",
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8.0):
                return {"ok": True, "mode": "node_agent_http_unloaded"}
        except Exception:
            pass

        if eff_restart:
            argv = shlex.split(eff_restart)
            if argv:
                proc = subprocess.run(
                    argv,
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Restart command exited {proc.returncode}: {proc.stderr.strip()}",
                    )
                return {
                    "ok": True,
                    "mode": "node_agent_restarted_grpc",
                    "note": "Recycled headless Draw Things server to release unified memory.",
                }

        return {
            "ok": True,
            "mode": "node_agent_cleared",
            "note": "HTTP unload endpoint unavailable and no restart command configured.",
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="PanelPress companion workstation node agent")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("PANELPRESS_NODE_MODELS_DIR") or "./models",
    )
    parser.add_argument(
        "--drawthings-http-url",
        default=os.environ.get("PANELPRESS_DRAWTHINGS_HTTP_URL") or "http://127.0.0.1:7860",
    )
    parser.add_argument("--restart-cmd", default=None)
    args = parser.parse_args()
    app = create_node_agent_app(
        models_dir=args.models_dir,
        drawthings_http_url=args.drawthings_http_url,
        restart_cmd=args.restart_cmd,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
