"""Opaque-box E2E pytest harness, subprocess lifecycle, OpenAPI gating, and mock fixtures."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")

import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.e2e.mocks import (
    MockDrawThingsGrpcServer,
    MockHeadroomServer,
    MockTiinyServer,
    MockWriterServer,
    get_free_tcp_port,
)

BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E markers dynamically without modifying pyproject.toml."""
    config.addinivalue_line("markers", "e2e: opaque-box end-to-end tests")
    config.addinivalue_line("markers", "tier1: Tier 1 primary feature behavior tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, error, and corner-case tests")
    config.addinivalue_line("markers", "tier3: Tier 3 cross-feature pairwise combination tests")
    config.addinivalue_line("markers", "tier4: Tier 4 full real-world workflow tests")


def is_strict_e2e() -> bool:
    return os.environ.get("PANELPRESS_E2E_STRICT", "0").strip() == "1"


def _normalize_openapi_path(path: str) -> str:
    """Normalize path template parameter names for comparison if needed."""
    return path.strip()


@dataclass
class IsolatedWorkspace:
    root: Path
    config_path: Path
    local_config_path: Path
    projects_dir: Path


@dataclass
class PanelPressServer:
    workspace: IsolatedWorkspace
    port: int
    process: subprocess.Popen[str]
    host: str = "127.0.0.1"
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    mounted_routes: set[tuple[str, str]] = field(default_factory=set)
    openapi_schema: dict[str, Any] = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def make_client(self, timeout: float = 15.0) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False)

    def refresh_openapi(self) -> None:
        with self.make_client(timeout=5.0) as client:
            resp = client.get("/openapi.json")
            resp.raise_for_status()
            schema = resp.json()
        self.openapi_schema = schema
        routes: set[tuple[str, str]] = set()
        for path, methods in (schema.get("paths") or {}).items():
            if not isinstance(methods, dict):
                continue
            for method in methods.keys():
                routes.add((method.upper(), _normalize_openapi_path(path)))
        self.mounted_routes = routes

    def has_endpoint(self, method: str, path_template: str) -> bool:
        target_m = method.upper()
        target_p = _normalize_openapi_path(path_template)
        if (target_m, target_p) in self.mounted_routes:
            return True
        # Also match ignoring parameter variable names (e.g. {id} vs {engine_id})
        import re

        norm_target = re.sub(r"\{[^}]+\}", "{_}", target_p)
        for m, p in self.mounted_routes:
            if m == target_m and re.sub(r"\{[^}]+\}", "{_}", p) == norm_target:
                return True
        return False

    def require_endpoint(self, method: str, path_template: str) -> None:
        if self.has_endpoint(method, path_template):
            return
        if is_strict_e2e():
            pytest.fail(
                f"STRICT MODE: Required Wave 1 endpoint {method.upper()} {path_template} "
                "is not mounted in OpenAPI schema!"
            )
        pytest.skip(f"Endpoint {method.upper()} {path_template} not mounted yet (pre-M5)")

    def require_m3_ready(self) -> None:
        """Check whether all M3 approval / live render / inpaint endpoints are mounted."""
        if (
            self.has_endpoint("POST", "/api/engines/{engine_id}/approval")
            and self.has_endpoint("DELETE", "/api/engines/{engine_id}/approval")
            and self.has_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
            and self.has_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
        ):
            return
        if is_strict_e2e():
            pytest.fail("STRICT MODE: M3 adapter/gate endpoints are not mounted in OpenAPI schema!")
        pytest.skip("M3 live adapter/gate routes not mounted yet (pre-M5)")

    def _read_logs(self) -> tuple[str, str]:
        if self.stdout_path is not None and self.stdout_path.exists():
            stdout = self.stdout_path.read_text(encoding="utf-8", errors="replace")
        else:
            stdout = self.process.stdout.read() if self.process.stdout else ""
        if self.stderr_path is not None and self.stderr_path.exists():
            stderr = self.stderr_path.read_text(encoding="utf-8", errors="replace")
        else:
            stderr = self.process.stderr.read() if self.process.stderr else ""
        return stdout, stderr

    def stop(self) -> tuple[int, str, str]:
        proc = self.process
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        stdout, stderr = self._read_logs()
        return proc.returncode or 0, stdout, stderr


def start_panelpress_server(
    workspace: IsolatedWorkspace,
    *,
    port: int | None = None,
    extra_env: dict[str, str] | None = None,
    startup_timeout: float = 25.0,
) -> PanelPressServer:
    chosen_port = port or get_free_tcp_port()
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PANELPRESS_CONFIG"] = str(workspace.config_path)
    env["PANELPRESS_LOCAL_CONFIG"] = str(workspace.local_config_path)
    env["PANELPRESS_PROJECTS_DIR"] = str(workspace.projects_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")
    if extra_env:
        env.update(extra_env)

    cmd = [
        sys.executable,
        "-m",
        "panelpress",
        "--host",
        "127.0.0.1",
        "--port",
        str(chosen_port),
        "--config",
        str(workspace.config_path),
        "--local-config",
        str(workspace.local_config_path),
        "--projects-dir",
        str(workspace.projects_dir),
    ]
    stdout_path = workspace.root / f"panelpress_{chosen_port}.stdout.log"
    stderr_path = workspace.root / f"panelpress_{chosen_port}.stderr.log"
    out_f = stdout_path.open("w", encoding="utf-8")
    err_f = stderr_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace.root),
            env=env,
            stdout=out_f,
            stderr=err_f,
            text=True,
            close_fds=True,
        )
    finally:
        out_f.close()
        err_f.close()
    server = PanelPressServer(
        workspace=workspace,
        port=chosen_port,
        process=proc,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )

    deadline = time.monotonic() + startup_timeout
    last_err: str = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = server._read_logs()
            raise RuntimeError(
                f"PanelPress server exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        try:
            with httpx.Client(base_url=server.base_url, timeout=1.0, trust_env=False) as cli:
                resp = cli.get("/api/health")
                if resp.status_code == 200 and resp.json().get("ok"):
                    server.refresh_openapi()
                    return server
                last_err = f"HTTP {resp.status_code}: {resp.text}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.1)

    rc, out, err = server.stop()
    raise RuntimeError(
        f"Timed out waiting for PanelPress server on {server.base_url} ({last_err}). "
        f"rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    )


def create_isolated_workspace(tmp_path: Path, *, local_config_data: dict[str, Any] | None = None) -> IsolatedWorkspace:
    root = tmp_path / "panelpress_e2e_ws"
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "studio.yaml"
    shutil.copy2(BASE_STUDIO_YAML, config_path)
    local_config_path = root / "studio.local.yaml"
    if local_config_data is not None:
        local_config_path.write_text(yaml.safe_dump(local_config_data, sort_keys=False), encoding="utf-8")
    projects_dir = root / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    return IsolatedWorkspace(
        root=root,
        config_path=config_path,
        local_config_path=local_config_path,
        projects_dir=projects_dir,
    )


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> IsolatedWorkspace:
    return create_isolated_workspace(tmp_path)


@pytest.fixture
def server_factory(tmp_path: Path) -> Iterator[Any]:
    running: list[PanelPressServer] = []

    def _spawn(
        workspace: IsolatedWorkspace | None = None,
        *,
        local_config_data: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
        subdir: str | None = None,
        startup_timeout: float = 25.0,
    ) -> PanelPressServer:
        ws = workspace
        if ws is None:
            base = tmp_path / (subdir or f"ws_{len(running)}")
            ws = create_isolated_workspace(base, local_config_data=local_config_data)
        srv = start_panelpress_server(ws, extra_env=extra_env, startup_timeout=startup_timeout)
        running.append(srv)
        return srv

    yield _spawn

    for srv in reversed(running):
        srv.stop()


@pytest.fixture(scope="module")
def shared_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[PanelPressServer]:
    base = tmp_path_factory.mktemp("panelpress_shared_e2e")
    ws = create_isolated_workspace(base)
    srv = start_panelpress_server(ws)
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def live_server(isolated_workspace: IsolatedWorkspace) -> Iterator[PanelPressServer]:
    srv = start_panelpress_server(isolated_workspace)
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def client(live_server: PanelPressServer) -> Iterator[httpx.Client]:
    with live_server.make_client() as cli:
        yield cli


@pytest.fixture
def mock_headroom() -> Iterator[MockHeadroomServer]:
    srv = MockHeadroomServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def mock_writer() -> Iterator[MockWriterServer]:
    srv = MockWriterServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def mock_tiiny() -> Iterator[MockTiinyServer]:
    srv = MockTiinyServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def mock_drawthings_grpc() -> Iterator[MockDrawThingsGrpcServer]:
    srv = MockDrawThingsGrpcServer().start()
    try:
        yield srv
    finally:
        srv.stop()
