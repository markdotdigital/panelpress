#!/usr/bin/env python3
"""
Read-only Protected Node Headroom Probe Service (`scripts/node_headroom_service.py`).

Exposes `GET /status` and `GET /health` on `0.0.0.0:7865` so PanelPress can inspect
unified memory headroom, resident LM Studio models, AC vs battery power state,
lid/clamshell state, and Draw Things availability before scheduling renders on
protected compute nodes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_PORT = int(os.environ.get("NODE_HEADROOM_PORT", "7865") or 7865)
LAUNCHAGENT_LABEL = "io.panelpress.node-headroom"
LMSTUDIO_CANDIDATE_URLS = ("http://127.0.0.1:1234",)
LMS_CLI_CANDIDATES = (
    os.path.expanduser("~/.lmstudio/bin/lms"),
    "/opt/homebrew/bin/lms",
    "/usr/local/bin/lms",
)


def parse_memory_pressure(raw: str) -> dict[str, Any]:
    """Parse `memory_pressure -Q` output for total bytes, page size, and free percentage."""
    text = str(raw or "")
    total_bytes: int | None = None
    free_pct: float | None = None

    m_tot = re.search(r"system\s+has\s+(\d+)", text, re.IGNORECASE)
    if m_tot:
        try:
            total_bytes = int(m_tot.group(1))
        except ValueError:
            total_bytes = None

    m_pct = re.search(
        r"memory\s+free\s+percentage:\s*(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE
    )
    if m_pct:
        try:
            free_pct = float(m_pct.group(1))
        except ValueError:
            free_pct = None

    total_gb = round(total_bytes / float(1024**3), 2) if total_bytes else None
    avail_gb = (
        round((total_gb * free_pct) / 100.0, 2)
        if (total_gb is not None and free_pct is not None)
        else None
    )
    return {
        "total_bytes": total_bytes,
        "total_ram_gb": total_gb,
        "memory_free_pct": free_pct,
        "memory_available_gb": avail_gb,
    }


def parse_vm_stat(raw: str) -> dict[str, Any]:
    """Parse macOS `vm_stat` output into page size and GiB buckets."""
    text = str(raw or "")
    page_size = 16384
    m_ps = re.search(r"page\s+size\s+of\s+(\d+)\s+bytes", text, re.IGNORECASE)
    if m_ps:
        try:
            page_size = max(4096, int(m_ps.group(1)))
        except ValueError:
            page_size = 16384

    def _pages(label: str) -> int:
        m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.?", text, re.MULTILINE | re.IGNORECASE)
        return int(m.group(1)) if m else 0

    def _gb(pages: int) -> float:
        return round((pages * page_size) / float(1024**3), 2)

    free_p = _pages("Pages free")
    inactive_p = _pages("Pages inactive")
    purgeable_p = _pages("Pages purgeable")
    speculative_p = _pages("Pages speculative")
    active_p = _pages("Pages active")
    wired_p = _pages("Pages wired down")
    comp_p = _pages("Pages occupied by compressor")

    return {
        "page_size": page_size,
        "free_gb": _gb(free_p),
        "inactive_gb": _gb(inactive_p),
        "purgeable_gb": _gb(purgeable_p),
        "speculative_gb": _gb(speculative_p),
        "active_gb": _gb(active_p),
        "wired_gb": _gb(wired_p),
        "compressed_gb": _gb(comp_p),
        "reclaimable_gb": _gb(free_p + inactive_p + purgeable_p + speculative_p),
    }


def parse_pmset_batt(raw: str) -> dict[str, Any]:
    """Parse `pmset -g batt` output into `power_source` (`ac`|`battery`|`unknown`) and `battery_pct`."""
    text = str(raw or "")
    low = text.lower()
    if "ac power" in low:
        power_source = "ac"
    elif "battery power" in low:
        power_source = "battery"
    else:
        power_source = "unknown"

    battery_pct: int | None = None
    m_pct = re.search(r"(\d{1,3})\s*%", text)
    if m_pct:
        try:
            battery_pct = max(0, min(100, int(m_pct.group(1))))
        except ValueError:
            battery_pct = None

    return {"power_source": power_source, "battery_pct": battery_pct}


def parse_lid_closed(raw: str) -> bool:
    """Parse `ioreg -r -k AppleClamshellState` output for closed-lid state."""
    text = str(raw or "")
    m = re.search(r'"AppleClamshellState"\s*=\s*(Yes|No|true|false)', text, re.IGNORECASE)
    if not m:
        return False
    return m.group(1).strip().lower() in ("yes", "true")


def _probe_tcp_open(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def probe_lmstudio_loaded_models(timeout: float = 0.6) -> list[dict[str, Any]]:
    """
    Detect any loaded models currently resident in LM Studio via REST `/api/v1/models`
    and `lms ps --json` fallback so large LLMs never silently collide with image renders.
    """
    loaded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for base_url in LMSTUDIO_CANDIDATE_URLS:
        try:
            req = urllib.request.Request(f"{base_url}/api/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    items = (
                        payload
                        if isinstance(payload, list)
                        else (payload.get("models") or payload.get("data") or [])
                    )
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        instances = item.get("loaded_instances")
                        is_loaded = (isinstance(instances, list) and len(instances) > 0) or bool(
                            item.get("loaded")
                        )
                        if not is_loaded:
                            continue
                        mid = str(
                            item.get("key") or item.get("id") or item.get("modelKey") or ""
                        ).strip()
                        if not mid or mid in seen_ids:
                            continue
                        size_bytes = item.get("size_bytes") or item.get("sizeBytes")
                        if (
                            not size_bytes
                            and isinstance(instances, list)
                            and isinstance(instances[0], dict)
                        ):
                            size_bytes = instances[0].get("size_bytes") or instances[0].get(
                                "sizeBytes"
                            )
                        size_gb = (
                            round(float(size_bytes) / float(1024**3), 2) if size_bytes else None
                        )
                        loaded.append({"id": mid, "size_gb": size_gb, "source": "http"})
                        seen_ids.add(mid)
        except Exception:
            pass

    if loaded:
        return loaded

    for cli in LMS_CLI_CANDIDATES:
        if not os.path.isfile(cli):
            continue
        try:
            res = subprocess.run(
                [cli, "ps", "--json"],
                capture_output=True,
                text=True,
                timeout=min(1.5, timeout + 0.8),
            )
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout.strip())
                rows = data if isinstance(data, list) else (data.get("models") or data.get("data") or [])
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    mid = str(
                        row.get("modelKey")
                        or row.get("identifier")
                        or row.get("id")
                        or row.get("path")
                        or ""
                    ).strip()
                    if not mid or mid in seen_ids:
                        continue
                    size_bytes = row.get("sizeBytes") or row.get("size_bytes")
                    size_gb = round(float(size_bytes) / float(1024**3), 2) if size_bytes else None
                    loaded.append({"id": mid, "size_gb": size_gb, "source": "lms_ps"})
                    seen_ids.add(mid)
                break
        except Exception:
            continue

    return loaded


def _run_cmd(args: list[str], timeout: float = 2.0) -> str:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return res.stdout or ""
    except Exception:
        return ""


def collect_node_headroom_status() -> dict[str, Any]:
    """Collect a fresh read-only node headroom & power snapshot."""
    mp_raw = _run_cmd(["memory_pressure", "-Q"], timeout=2.0)
    vm_raw = _run_cmd(["vm_stat"], timeout=2.0)
    batt_raw = _run_cmd(["pmset", "-g", "batt"], timeout=2.0)
    lid_raw = _run_cmd(["ioreg", "-r", "-k", "AppleClamshellState"], timeout=2.0)
    memsize_raw = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=1.0).strip()

    mp = parse_memory_pressure(mp_raw)
    vm = parse_vm_stat(vm_raw)
    batt = parse_pmset_batt(batt_raw)
    lid_closed = parse_lid_closed(lid_raw)

    total_ram_gb = mp.get("total_ram_gb")
    if total_ram_gb is None and memsize_raw.isdigit():
        total_ram_gb = round(int(memsize_raw) / float(1024**3), 2)

    avail_gb = mp.get("memory_available_gb")
    if avail_gb is None and vm.get("reclaimable_gb") is not None:
        avail_gb = vm["reclaimable_gb"]

    lms_loaded = probe_lmstudio_loaded_models(timeout=0.6)
    pgrep_out = (
        _run_cmd(["pgrep", "-x", "DrawThings"], timeout=1.0).strip()
        or _run_cmd(["pgrep", "-x", "Draw Things"], timeout=1.0).strip()
    )
    dt_port_open = _probe_tcp_open(
        "127.0.0.1", int(os.environ.get("DRAWTHINGS_PORT", "7859") or 7859)
    )
    dt_running = bool(pgrep_out or dt_port_open)

    return {
        "ok": True,
        "host": socket.gethostname(),
        "timestamp": round(time.time(), 3),
        "total_ram_gb": total_ram_gb,
        "memory_free_pct": mp.get("memory_free_pct"),
        "memory_available_gb": avail_gb,
        "vm_stat": vm,
        "power_source": batt["power_source"],
        "battery_pct": batt["battery_pct"],
        "lid_closed": lid_closed,
        "lmstudio_loaded_models": lms_loaded,
        "lmstudio_loaded": len(lms_loaded) > 0,
        "drawthings_running": dt_running,
        "drawthings_port_open": dt_port_open,
    }


class _HeadroomCache:
    """Thread-safe 1s background cache so GET /status never blocks on subprocesses during GPU sync."""

    def __init__(
        self,
        *,
        refresh_interval_sec: float = 1.0,
        max_stale_sec: float = 5.0,
        collector: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.refresh_interval_sec = max(0.05, float(refresh_interval_sec))
        self.max_stale_sec = max(0.1, float(max_stale_sec))
        self._collector = collector or collect_node_headroom_status
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot: dict[str, Any] | None = None
        self._last_ok_mono: float | None = None

    def refresh_once(self) -> dict[str, Any]:
        snap = self._collector()
        now = time.monotonic()
        with self._lock:
            self._snapshot = dict(snap)
            self._last_ok_mono = now
        return snap

    def get_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._snapshot is None or self._last_ok_mono is None:
                return None
            age = max(0.0, time.monotonic() - self._last_ok_mono)
            if age > self.max_stale_sec:
                return None
            return {**self._snapshot, "cache_age_sec": round(age, 3)}

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.refresh_interval_sec):
            try:
                self.refresh_once()
            except Exception:
                pass

    def start(self) -> None:
        self._stop_event.clear()
        try:
            self.refresh_once()
        except Exception:
            pass
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class NodeHeadroomHandler(BaseHTTPRequestHandler):
    server_version = "NodeHeadroomService/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/", "/status", "/health"):
            cache = getattr(self.server, "headroom_cache", None)
            if cache is not None:
                snap = cache.get_snapshot()
                if snap is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"ok": False, "error": "headroom cache stale"},
                    )
                    return
            else:
                snap = collect_node_headroom_status()
            self._send_json(HTTPStatus.OK, snap)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})


def install_launchagent(port: int = DEFAULT_PORT) -> Path:
    """Install & start `~/Library/LaunchAgents/io.panelpress.node-headroom.plist`."""
    src_script = Path(__file__).resolve()
    app_support_dir = Path.home() / "Library" / "Application Support" / "PanelPress"
    app_support_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path.home() / "Library" / "Logs" / "PanelPress"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "node_headroom_service.log"

    installed_script = app_support_dir / "node_headroom_service.py"
    if src_script != installed_script:
        shutil.copy2(src_script, installed_script)
        os.chmod(installed_script, 0o755)
    plist_dir = Path.home() / "Library" / "LaunchAgents"
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path = plist_dir / f"{LAUNCHAGENT_LABEL}.plist"
    python_bin = sys.executable or "/usr/bin/python3"

    plist_body = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LAUNCHAGENT_LABEL}</string>
    <key>WorkingDirectory</key>
    <string>{app_support_dir}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_bin}</string>
        <string>{installed_script}</string>
        <string>--port</string>
        <string>{int(port)}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_file}</string>
    <key>StandardErrorPath</key>
    <string>{log_file}</string>
</dict>
</plist>
"""
    plist_path.write_text(plist_body, encoding="utf-8")
    uid = str(os.getuid())
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}/{LAUNCHAGENT_LABEL}"],
        capture_output=True,
        text=True,
    )
    boot = subprocess.run(
        ["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)],
        capture_output=True,
        text=True,
    )
    if boot.returncode != 0:
        raise RuntimeError(
            f"launchctl bootstrap failed ({boot.returncode}): {boot.stderr.strip()}"
        )
    return plist_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Node Headroom HTTP Service")
    parser.add_argument("--bind", default="0.0.0.0", help="Bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default 7865)")
    parser.add_argument("--once", action="store_true", help="Print headroom JSON once and exit")
    parser.add_argument(
        "--install-launchagent", action="store_true", help="Install & start user LaunchAgent"
    )
    args = parser.parse_args()

    if args.install_launchagent:
        plist = install_launchagent(port=args.port)
        print(f"Installed & started LaunchAgent: {plist} (port {args.port})")
        return

    if args.once:
        print(json.dumps(collect_node_headroom_status(), indent=2))
        return

    httpd = ThreadingHTTPServer((args.bind, int(args.port)), NodeHeadroomHandler)
    cache = _HeadroomCache(refresh_interval_sec=1.0, max_stale_sec=5.0)
    cache.start()
    httpd.headroom_cache = cache  # type: ignore[attr-defined]
    print(f"Node headroom service listening on http://{args.bind}:{args.port}/status", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cache.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
