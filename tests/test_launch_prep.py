"""Tests for zero-config Tiiny env registration, --selfcheck CLI, and showcase manifest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from panelpress.adapters.tiiny import default_tiiny_urls, tiiny_headers
from panelpress.config import ConfigManager, get_config_paths

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def test_env_tiiny_endpoint_registers_runtime_engine_without_writing_disk(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = tmp_path / "studio.local.yaml"

    monkeypatch.setenv("TIINY_BASE", "http://127.0.0.1:8080/v1/")
    monkeypatch.setenv("TIINY_KEY", "secret-key-should-not-write")

    mgr = ConfigManager(config_path=cfg_path, local_config_path=loc_path)
    cfg = mgr.load()

    tiiny_engines = [e for e in cfg.engines if e.adapter == "tiiny_ai"]
    assert len(tiiny_engines) == 1
    assert tiiny_engines[0].id == "tiiny-pocket"
    assert tiiny_engines[0].endpoint == "http://127.0.0.1:8080"
    assert tiiny_engines[0].api_key_env == "TIINY_KEY"
    assert tiiny_engines[0].npu_cap_pct == 88
    assert not loc_path.exists()

    # Does not duplicate when custom tiiny_ai engine exists in studio.local.yaml
    loc_path.write_text(
        "engines:\n  - id: custom-tiiny\n    name: Custom Tiiny\n    role: both\n    adapter: tiiny_ai\n    endpoint: http://localhost:8081\n",
        encoding="utf-8",
    )
    cfg2 = mgr.load()
    tiiny_engines2 = [e for e in cfg2.engines if e.adapter == "tiiny_ai"]
    assert [e.id for e in tiiny_engines2] == ["custom-tiiny"]


def test_farm_env_vars_and_adapter_helpers(tmp_path: Path, monkeypatch) -> None:
    farm_dir = tmp_path / "farm_data"
    monkeypatch.delenv("PANELPRESS_LOCAL_CONFIG", raising=False)
    monkeypatch.delenv("PANELPRESS_PORT", raising=False)
    monkeypatch.delenv("PANELPRESS_PROJECTS_DIR", raising=False)
    monkeypatch.setenv("FARM_DATA_DIR", str(farm_dir))
    monkeypatch.setenv("TIINYAPP_PORT", "9123")
    monkeypatch.setenv("PANELPRESS_TIINY_ENDPOINT", "http://127.0.0.1:8085/v1")
    monkeypatch.delenv("TIINY_API_KEY", raising=False)
    monkeypatch.setenv("TIINY_KEY", "tok_from_farm")

    _, loc = get_config_paths(config_path=BASE_STUDIO_YAML)
    assert loc == farm_dir / "studio.local.yaml"

    mgr = ConfigManager(config_path=BASE_STUDIO_YAML, local_config_path=loc)
    cfg = mgr.load()
    assert cfg.server.port == 9123
    assert cfg.server.projects_dir == str(farm_dir / "projects")

    # Explicit projects_dir_override always wins over FARM_DATA_DIR
    override_dir = tmp_path / "explicit_projects"
    mgr_ov = ConfigManager(
        config_path=BASE_STUDIO_YAML,
        local_config_path=loc,
        projects_dir_override=override_dir,
    )
    assert mgr_ov.load().server.projects_dir == str(override_dir)

    urls = default_tiiny_urls()
    assert "http://127.0.0.1:8085" in urls
    hdrs = tiiny_headers()
    assert hdrs["Authorization"] == "Bearer tok_from_farm"


def test_cli_selfcheck_module_runs_offline(tmp_path: Path) -> None:
    loc_path = tmp_path / "studio.local.yaml"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "panelpress",
            "--selfcheck",
            "--config",
            str(BASE_STUDIO_YAML),
            "--local-config",
            str(loc_path),
            "--projects-dir",
            str(tmp_path / "projects"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip())
    assert payload["ok"] is True
    assert payload["fonts"] == 14
    assert not loc_path.exists()


def test_tiinyapp_farm_manifest_has_required_fields() -> None:
    manifest_path = REPO_ROOT / "docs" / "tiinyapp-farm-manifest.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    required = {
        "id",
        "name",
        "pitch",
        "description",
        "version",
        "author",
        "license",
        "screenshots",
        "entry",
        "requires",
        "permissions",
        "tags",
        "verified",
        "addedAt",
        "updatedAt",
    }
    assert required.issubset(set(data.keys()))
    assert data["id"] == "panelpress"
    assert len(data["pitch"]) <= 100
    assert data["license"] == "MIT"
    assert data["repo"] == "https://github.com/markdotdigital/panelpress"
    assert data["health"] == "/api/health"
    assert data["entry"]["python"] == "panelpress"
    assert data["requires"]["ports"] == [8090]
