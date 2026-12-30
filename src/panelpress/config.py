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


ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")

_RAW_SECRET_PREFIXES: tuple[str, ...] = (
    "sk-",
    "aiza",
    "xi-",
    "r8_",
    "fal_",
    "fal-",
    "hf_",
    "gsk_",
    "xai-",
    "or-",
    "pk_",
    "rk_",
    "ak_",
    "ghp_",
    "eyj",
)

CANONICAL_API_KEY_ENV_BY_ADAPTER: dict[str, str] = {
    "openai_image": "OPENAI_API_KEY",
    "openai_tts": "OPENAI_API_KEY",
    "openai_compat": "OPENAI_API_KEY",
    "gemini_image": "GEMINI_API_KEY",
    "gemini_tts": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "elevenlabs_tts": "ELEVENLABS_API_KEY",
    "fal_ai": "FAL_KEY",
    "runpod_serverless": "RUNPOD_API_KEY",
    "tiiny_ai": "TIINY_API_KEY",
}


def looks_like_raw_api_key(value: str | None) -> bool:
    """Return True when `value` looks like a pasted API key rather than an env var name."""
    raw = str(value or "").strip()
    if not raw:
        return False
    # Canonical uppercase env var names (e.g. FAL_KEY, OPENAI_API_KEY, HF_TOKEN) are NEVER raw secrets
    if ENV_VAR_NAME_RE.fullmatch(raw):
        return False
    low = raw.lower()
    if any(low.startswith(pfx) for pfx in _RAW_SECRET_PREFIXES):
        return True
    # Mixed-case or punctuation-containing tokens >= 16 chars are almost certainly raw secrets.
    if len(raw) >= 16 and not raw.isupper():
        return True
    if len(raw) >= 24 and any(ch in raw for ch in ("-", ".", ":", "/", "+")):
        return True
    return False


def canonical_secret_env_name(adapter: str | None, engine_id: str | None = None) -> str:
    """Return the canonical environment variable name for a given adapter/engine."""
    adp = str(adapter or "").strip().lower()
    if adp in CANONICAL_API_KEY_ENV_BY_ADAPTER:
        return CANONICAL_API_KEY_ENV_BY_ADAPTER[adp]
    eid = re.sub(r"[^A-Za-z0-9]+", "_", str(engine_id or "ENGINE").strip().upper()).strip("_")
    if not eid or not eid[0].isalpha():
        eid = f"ENGINE_{eid or 'CUSTOM'}"
    return f"{eid[:48]}_API_KEY"


_RAW_KEY_TOKEN_RE = re.compile(
    r"(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_\-]{12,}|AIza[0-9A-Za-z_\-]{16,}|xi-[A-Za-z0-9_\-]{12,}|"
    r"r8_[A-Za-z0-9_\-]{12,}|fal_[A-Za-z0-9_\-]{12,}|hf_[A-Za-z0-9_\-]{12,}|"
    r"gsk_[A-Za-z0-9_\-]{12,}|xai-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9_\-]{12,})"
)
_INLINE_QUERY_KEY_RE = re.compile(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", re.IGNORECASE)
_INLINE_BEARER_RE = re.compile(r"((?:authorization|bearer|x-api-key)\s*[:=]?\s*(?:bearer\s+)?)[A-Za-z0-9._\-]{12,}", re.IGNORECASE)


def redact_raw_api_keys(text: str | None) -> str:
    """Scrub raw API keys, Bearer tokens, and query-param keys from error or status text."""
    raw = str(text or "")
    if not raw:
        return ""
    scrubbed = _RAW_KEY_TOKEN_RE.sub("[REDACTED]", raw)
    scrubbed = _INLINE_QUERY_KEY_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _INLINE_BEARER_RE.sub(r"\1[REDACTED]", scrubbed)
    return scrubbed


def load_dotenv_file(env_path: Path, *, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE pairs from a local `.env` file into `os.environ` without logging values."""
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        raw_text = env_path.read_text(encoding="utf-8")
    except OSError:
        return loaded
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        key, val = stripped.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            val = re.sub(r"\s+#.*$", "", val).strip()
        if not ENV_VAR_NAME_RE.fullmatch(key) or not val:
            continue
        if override or not os.environ.get(key):
            os.environ[key] = val
            loaded[key] = val
    return loaded


def persist_dotenv_secret(env_path: Path, env_name: str, secret_value: str) -> None:
    """Atomically store `env_name=secret_value` in `env_path` (0o600) and update `os.environ`."""
    clean_name = str(env_name or "").strip()
    clean_val = str(secret_value or "").strip().replace("\r", "").replace("\n", "")
    if not ENV_VAR_NAME_RE.fullmatch(clean_name):
        raise ValueError(f"Invalid environment variable name: {clean_name!r}")
    if not clean_val:
        raise ValueError(f"Cannot persist empty secret for {clean_name!r}")
    os.environ[clean_name] = clean_val
    try:
        env_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigWriteError(f"Cannot create directory for {env_path}: {exc}") from exc

    existing_lines: list[str] = []
    if env_path.is_file():
        try:
            existing_lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            existing_lines = []

    updated_lines: list[str] = []
    replaced = False
    for line in existing_lines:
        stripped = line.strip()
        cand_key = ""
        if stripped and not stripped.startswith("#") and "=" in stripped:
            lhs = stripped[7:].strip() if stripped.startswith("export ") else stripped
            cand_key = lhs.split("=", 1)[0].strip()
        if cand_key == clean_name:
            if not replaced:
                updated_lines.append(f"{clean_name}={clean_val}")
                replaced = True
        else:
            updated_lines.append(line)
    if not replaced:
        updated_lines.append(f"{clean_name}={clean_val}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=env_path.parent,
            prefix=".env.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write("\n".join(updated_lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, env_path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ConfigWriteError(f"Cannot write secret to {env_path}: {exc}") from exc


def sanitize_engine_secret_fields(
    eng_dict: dict[str, Any],
    *,
    env_path: Path | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    """Extract raw pasted API keys into env/`.env` and store only canonical env var names."""
    out = copy.deepcopy(eng_dict)
    adapter = out.get("adapter")
    engine_id = out.get("id")

    direct_secret = out.pop("api_key", None)
    direct_secret_str = str(direct_secret).strip() if direct_secret is not None else ""

    for field_name in ("api_key_env", "secret_env"):
        raw_val = out.get(field_name)
        if isinstance(raw_val, str) and looks_like_raw_api_key(raw_val):
            raw_secret = raw_val.strip()
            env_name = canonical_secret_env_name(adapter, engine_id)
            if persist and env_path is not None:
                persist_dotenv_secret(env_path, env_name, raw_secret)
            else:
                os.environ.setdefault(env_name, raw_secret)
            out[field_name] = env_name

    if direct_secret_str:
        target_env = ""
        for cand_field in ("api_key_env", "secret_env"):
            cand = str(out.get(cand_field) or "").strip()
            if cand and ENV_VAR_NAME_RE.fullmatch(cand):
                target_env = cand
                break
        if not target_env:
            target_env = canonical_secret_env_name(adapter, engine_id)
        if persist and env_path is not None:
            persist_dotenv_secret(env_path, target_env, direct_secret_str)
        else:
            os.environ[target_env] = direct_secret_str
        out["api_key_env"] = target_env

    return out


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
            env_path = self.local_path.parent / ".env"
            load_dotenv_file(env_path, override=False)
            base_data = _read_yaml_dict(self.base_path)
            local_data = _read_yaml_dict(self.local_path)
            merged = deep_merge_config(base_data, local_data)

            # Hydrate and sanitize any raw API keys accidentally pasted in studio.local.yaml
            # so they work immediately AND never leak in /api/engines responses or probe errors.
            sanitized_engines: list[dict[str, Any]] = []
            for raw_eng in merged.get("engines") or []:
                if isinstance(raw_eng, dict):
                    sanitized_engines.append(
                        sanitize_engine_secret_fields(raw_eng, env_path=env_path, persist=False)
                    )
            merged["engines"] = sanitized_engines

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

    def upsert_engine(
        self,
        engine: EngineConfig,
        *,
        raw_api_key: str | None = None,
    ) -> StudioConfig:
        with self._lock:
            if self.local_path.is_dir():
                raise ConfigWriteError(
                    f"Config path {self.local_path} is a directory, expected a YAML file. "
                    "Mount a writable config directory such as ./config:/app/config:rw."
                )
            if self.local_path.exists() and not os.access(self.local_path, os.W_OK):
                raise ConfigWriteError(
                    f"{self.local_path} is read-only; make it writable or mount :rw"
                )
            env_path = self.local_path.parent / ".env"
            eng_payload = engine.model_dump()
            if raw_api_key is not None and str(raw_api_key).strip():
                eng_payload["api_key"] = str(raw_api_key).strip()
            eng_payload = sanitize_engine_secret_fields(
                eng_payload, env_path=env_path, persist=True
            )
            validated = EngineConfig.model_validate(eng_payload)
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
            raw_api_key: str | None = None
            for k, v in patch.items():
                if k == "api_key":
                    if v is not None and str(v).strip():
                        raw_api_key = str(v).strip()
                    continue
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
            return self.upsert_engine(validated, raw_api_key=raw_api_key)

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
