"""Declarative studio.yaml + studio.local.yaml config loading, deep merge, and atomic persistence."""

from __future__ import annotations

import copy
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import yaml

from panelpress.models import EngineConfig, StudioConfig


class ConfigWriteError(PermissionError):
    """Raised when studio.local.yaml cannot be persisted (e.g., mounted read-only)."""


def _normalize_tiiny_base_url(raw: str | None) -> str | None:
    """Normalize PANELPRESS_TIINY_ENDPOINT / TIINY_BASE / TIINY_HOST to base broker URL."""
    val = (raw or "").strip()
    if not val:
        return None
    if "://" not in val:
        val = f"http://{val}"
    val = val.rstrip("/")
    if val.lower().endswith("/v1"):
        val = val[:-3].rstrip("/")
    return val or None


def _normalize_tiiny_endpoint_from_env() -> str | None:
    for env_key in ("PANELPRESS_TIINY_ENDPOINT", "TIINY_BASE"):
        norm = _normalize_tiiny_base_url(os.environ.get(env_key))
        if norm:
            return norm
    host = (os.environ.get("TIINY_HOST") or "").strip()
    if host:
        return _normalize_tiiny_base_url(host)
    return None


def get_config_paths(
    config_path: str | Path | None = None,
    local_config_path: str | Path | None = None,
) -> tuple[Path, Path]:
    base = Path(config_path or os.environ.get("PANELPRESS_CONFIG") or "studio.yaml")
    if local_config_path is not None:
        local = Path(local_config_path)
    elif os.environ.get("PANELPRESS_LOCAL_CONFIG"):
        local = Path(os.environ["PANELPRESS_LOCAL_CONFIG"])
    elif os.environ.get("FARM_DATA_DIR") or os.environ.get("TIINY_DATA_DIR"):
        data_dir = os.environ.get("FARM_DATA_DIR") or os.environ.get("TIINY_DATA_DIR") or "."
        local = Path(data_dir) / "studio.local.yaml"
    elif config_path is not None and Path(config_path).parent != Path("."):
        local = base.parent / "studio.local.yaml"
    else:
        local = Path("studio.local.yaml")
    return base, local


def slugify_engine_id(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not cleaned:
        cleaned = "engine"
    if not cleaned[0].isalnum():
        cleaned = f"e-{cleaned}"
    return cleaned[:64]


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def deep_merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge studio.yaml and studio.local.yaml dicts with id-keyed engine list merge."""
    merged: dict[str, Any] = {}

    base_server = base.get("server") if isinstance(base.get("server"), dict) else {}
    ov_server = override.get("server") if isinstance(override.get("server"), dict) else {}
    merged["server"] = _deep_merge_dicts(base_server, ov_server)

    # Merge any extra top-level keys (excluding engines / removed_engine_ids / server)
    for key, val in base.items():
        if key not in {"server", "engines", "removed_engine_ids"}:
            merged[key] = copy.deepcopy(val)
    for key, val in override.items():
        if key not in {"server", "engines", "removed_engine_ids"}:
            if isinstance(val, dict) and isinstance(merged.get(key), dict):
                merged[key] = _deep_merge_dicts(merged[key], val)
            else:
                merged[key] = copy.deepcopy(val)

    removed_ids = {
        str(eid) for eid in (override.get("removed_engine_ids") or []) if eid is not None
    }

    engines_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for raw_eng in base.get("engines") or []:
        if not isinstance(raw_eng, dict) or "id" not in raw_eng:
            continue
        eid = str(raw_eng["id"])
        if eid in removed_ids:
            continue
        engines_by_id[eid] = copy.deepcopy(raw_eng)
        order.append(eid)

    for raw_ov in override.get("engines") or []:
        if not isinstance(raw_ov, dict) or "id" not in raw_ov:
            continue
        eid = str(raw_ov["id"])
        if eid in engines_by_id:
            engines_by_id[eid] = _deep_merge_dicts(engines_by_id[eid], raw_ov)
        else:
            engines_by_id[eid] = copy.deepcopy(raw_ov)
            order.append(eid)

    merged["engines"] = [engines_by_id[eid] for eid in order]
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if path.is_dir():
        raise ConfigWriteError(
            f"Config path {path} is a directory, expected a YAML file. "
            "If using Docker bind mounts, mount a writable config directory "
            "(e.g., ./config:/app/config:rw with PANELPRESS_LOCAL_CONFIG=/app/config/studio.local.yaml)."
        )
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(loaded).__name__}")
    return loaded


def _atomic_write_yaml(path: Path, data: dict[str, Any]) -> None:
    if path.is_dir():
        raise ConfigWriteError(
            f"Config path {path} is a directory, expected a YAML file. "
            "Mount a writable config directory such as ./config:/app/config:rw."
        )
    if path.exists() and not os.access(path, os.W_OK):
        raise ConfigWriteError(
            f"{path} is read-only; make it writable or mount :rw"
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigWriteError(
            f"{path} is not writable ({exc}); mount :rw or edit on host"
        ) from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ConfigWriteError(
            f"Cannot write {path} ({exc}); if mounted read-only, mount :rw or edit on host"
        ) from exc


_NULLABLE_ENGINE_FIELDS = frozenset(
    {
        "default_model",
        "endpoint",
        "secret_env",
        "api_key_env",
        "device_limits",
        "guard_policy",
    }
)


class ConfigManager:
    """Thread-safe config manager reading studio.yaml (RO) and persisting edits to studio.local.yaml."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        local_config_path: str | Path | None = None,
        projects_dir_override: str | Path | None = None,
    ) -> None:
        self.base_path, self.local_path = get_config_paths(config_path, local_config_path)
        self._projects_dir_override = str(projects_dir_override) if projects_dir_override is not None else None
        self._lock = threading.RLock()
        self._cached: StudioConfig | None = None

    def load(self) -> StudioConfig:
        with self._lock:
            base_data = _read_yaml_dict(self.base_path)
            local_data = _read_yaml_dict(self.local_path)
            merged = deep_merge_config(base_data, local_data)

            # Non-persisted runtime environment & CLI overrides
            server = merged.setdefault("server", {})
            if os.environ.get("PANELPRESS_HOST"):
                server["host"] = os.environ["PANELPRESS_HOST"]
            if os.environ.get("PANELPRESS_PORT"):
                server["port"] = int(os.environ["PANELPRESS_PORT"])
            elif os.environ.get("TIINYAPP_PORT"):
                server["port"] = int(os.environ["TIINYAPP_PORT"])
            if os.environ.get("PANELPRESS_PROJECTS_DIR"):
                server["projects_dir"] = os.environ["PANELPRESS_PROJECTS_DIR"]
            elif os.environ.get("FARM_DATA_DIR") or os.environ.get("TIINY_DATA_DIR"):
                data_dir = os.environ.get("FARM_DATA_DIR") or os.environ.get("TIINY_DATA_DIR") or "."
                server["projects_dir"] = str(Path(data_dir) / "projects")
            if self._projects_dir_override is not None:
                server["projects_dir"] = self._projects_dir_override
            raw_vlm_limit = (os.environ.get("PANELPRESS_VLM_ASK_HOURLY_LIMIT") or "").strip()
            if raw_vlm_limit:
                try:
                    parsed_limit = int(raw_vlm_limit)
                except ValueError:
                    parsed_limit = -1  # malformed env value: ignore, keep the configured limit
                if parsed_limit >= 0:
                    server["vlm_ask_hourly_limit"] = parsed_limit

            # Zero-config Tiiny runtime registration (never written to studio.local.yaml)
            tiiny_url = _normalize_tiiny_endpoint_from_env()
            if tiiny_url:
                removed_ids = {
                    str(eid)
                    for eid in (local_data.get("removed_engine_ids") or [])
                    if eid is not None
                }
                has_tiiny = any(
                    isinstance(e, dict) and e.get("adapter") == "tiiny_ai"
                    for e in merged.get("engines") or []
                )
                if not has_tiiny and "tiiny-pocket" not in removed_ids:
                    merged.setdefault("engines", []).append(
                        {
                            "id": "tiiny-pocket",
                            "name": "Tiiny AI Pocket Lab",
                            "role": "both",
                            "adapter": "tiiny_ai",
                            "enabled": True,
                            "endpoint": tiiny_url,
                            "api_key_env": "TIINY_KEY" if os.environ.get("TIINY_KEY") else "TIINY_API_KEY",
                            "npu_cap_pct": 88,
                        }
                    )

            cfg = StudioConfig.model_validate(merged)
            self._cached = cfg
            return cfg

    @property
    def config(self) -> StudioConfig:
        with self._lock:
            if self._cached is None:
                return self.load()
            return self._cached

    def get_engine(self, engine_id: str) -> EngineConfig | None:
        cfg = self.load()
        for eng in cfg.engines:
            if eng.id == engine_id:
                return eng
        return None

    def upsert_engine(self, engine: EngineConfig) -> StudioConfig:
        with self._lock:
            validated = EngineConfig.model_validate(engine.model_dump())
            base_data = _read_yaml_dict(self.base_path)
            base_eng = next(
                (
                    e
                    for e in (base_data.get("engines") or [])
                    if isinstance(e, dict) and e.get("id") == validated.id
                ),
                None,
            )
            local_data = _read_yaml_dict(self.local_path)
            eng_dict = validated.model_dump(exclude_none=True)
            if isinstance(base_eng, dict):
                for nullable_key in _NULLABLE_ENGINE_FIELDS:
                    if nullable_key in base_eng and getattr(validated, nullable_key) is None:
                        eng_dict[nullable_key] = None

            engines = list(local_data.get("engines") or [])
            replaced = False
            for idx, item in enumerate(engines):
                if isinstance(item, dict) and item.get("id") == validated.id:
                    engines[idx] = eng_dict
                    replaced = True
                    break
            if not replaced:
                engines.append(eng_dict)
            local_data["engines"] = engines

            if "removed_engine_ids" in local_data and isinstance(local_data["removed_engine_ids"], list):
                local_data["removed_engine_ids"] = [
                    eid for eid in local_data["removed_engine_ids"] if eid != validated.id
                ]
                if not local_data["removed_engine_ids"]:
                    local_data.pop("removed_engine_ids", None)

            _atomic_write_yaml(self.local_path, local_data)
            return self.load()

    def patch_engine(self, engine_id: str, patch: dict[str, Any]) -> StudioConfig:
        with self._lock:
            current_cfg = self.load()
            existing = next((e for e in current_cfg.engines if e.id == engine_id), None)
            if existing is None:
                raise KeyError(f"Unknown engine: {engine_id}")

            existing_dict = existing.model_dump(exclude_none=True)
            clean_patch: dict[str, Any] = {}
            for k, v in patch.items():
                if v is None:
                    if k in _NULLABLE_ENGINE_FIELDS:
                        existing_dict.pop(k, None)
                        clean_patch[k] = None
                    else:
                        raise ValueError(f"Field {k!r} cannot be null")
                else:
                    clean_patch[k] = v
            merged_dict = _deep_merge_dicts(existing_dict, clean_patch)
            merged_dict["id"] = engine_id
            validated = EngineConfig.model_validate(merged_dict)
            return self.upsert_engine(validated)

    def delete_engine(self, engine_id: str) -> StudioConfig:
        with self._lock:
            current_cfg = self.load()
            if not any(e.id == engine_id for e in current_cfg.engines):
                raise KeyError(f"Unknown engine: {engine_id}")

            base_data = _read_yaml_dict(self.base_path)
            base_ids = {
                str(e["id"])
                for e in (base_data.get("engines") or [])
                if isinstance(e, dict) and "id" in e
            }

            local_data = _read_yaml_dict(self.local_path)
            engines = [
                e
                for e in (local_data.get("engines") or [])
                if not (isinstance(e, dict) and e.get("id") == engine_id)
            ]
            local_data["engines"] = engines

            if engine_id in base_ids or (
                engine_id == "tiiny-pocket" and _normalize_tiiny_endpoint_from_env() is not None
            ):
                removed = list(local_data.get("removed_engine_ids") or [])
                if engine_id not in removed:
                    removed.append(engine_id)
                local_data["removed_engine_ids"] = removed

            _atomic_write_yaml(self.local_path, local_data)
            return self.load()
