"""Configuration management utilities for the data-management subsystem.

The :class:`ConfigManager` class loads configuration from YAML or JSON files,
merges environment-variable overrides, and exposes validated, structured
settings for other modules. The focus is to keep database credentials and
service integrations in one place while making it trivial to operate the
system in multiple environments (local development, CI, and production).

The configuration layout is intentionally small:

```
root
├── database          # connection details for PostgreSQL
├── database_profiles # optional named profile overrides
└── services          # third-party integrations (e.g. Glassnode)
```

Environment variable overrides follow the pattern ``SECTION_KEY``. For
instance, ``DB_HOST`` overrides ``database.host`` while ``GLASSNODE_API_KEY``
overrides ``services.glassnode.api_key``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional
import json
import logging
import os

import yaml

LOGGER = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parent
_DEFAULT_CONFIG = _ROOT / "default_config.yaml"


@dataclass(slots=True)
class DatabaseConfig:
    """Normalized representation of PostgreSQL connection parameters."""

    host: str = "localhost"
    port: int = 5432
    database: str = "fhvm"
    user: str = "fhvm_admin"
    password: str = ""
    sslmode: Optional[str] = None
    connect_timeout: int = 10
    application_name: Optional[str] = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DatabaseConfig":
        data = {key: payload.get(key, getattr(cls, key)) for key in cls.__annotations__}
        if isinstance(data.get("port"), str):
            data["port"] = int(data["port"])  # type: ignore[assignment]
        if isinstance(data.get("connect_timeout"), str):
            data["connect_timeout"] = int(data["connect_timeout"])  # type: ignore[assignment]
        return cls(**data)  # type: ignore[arg-type]

    def as_connect_kwargs(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "connect_timeout": self.connect_timeout,
        }
        if self.password:
            payload["password"] = self.password
        if self.sslmode:
            payload["sslmode"] = self.sslmode
        if self.application_name:
            payload["application_name"] = self.application_name
        return payload


@dataclass(slots=True)
class ValidationReport:
    """Holds configuration validation diagnostics."""

    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_on_error(self) -> None:
        if self.errors:
            raise ValueError("Invalid configuration: " + "; ".join(self.errors))


class ConfigManager:
    """Loads configuration and provides structured accessors."""

    def __init__(
        self,
        config_path: Optional[os.PathLike[str] | str] = None,
        *,
        load_environment: bool = True,
    ) -> None:
        self._path = Path(config_path) if config_path else _DEFAULT_CONFIG
        if not self._path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self._path}")

        self._data: MutableMapping[str, Any] = self._load_file(self._path)
        if load_environment:
            self.apply_environment_overrides()
        self.validate().raise_on_error()

    # ------------------------------------------------------------------
    # basic operations
    # ------------------------------------------------------------------
    @staticmethod
    def _load_file(path: Path) -> MutableMapping[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            if path.suffix.lower() in {".yaml", ".yml"}:
                payload = yaml.safe_load(handle) or {}
            elif path.suffix.lower() == ".json":
                payload = json.load(handle)
            else:
                raise ValueError(f"Unsupported configuration format: {path.suffix}")
        if not isinstance(payload, MutableMapping):
            raise TypeError("Configuration root must be a mapping")
        return payload

    def reload(self) -> None:
        self._data = self._load_file(self._path)
        self.apply_environment_overrides()
        self.validate().raise_on_error()

    # ------------------------------------------------------------------
    # accessors
    # ------------------------------------------------------------------
    def raw(self) -> Mapping[str, Any]:
        return {"database": {}, "database_profiles": {}, "services": {}, **self._data}

    def get(self, dotted_key: str, default: Any | None = None) -> Any:
        node: Any = self._data
        for part in dotted_key.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            else:
                return default
        return node

    def set(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        node: MutableMapping[str, Any] = self._data
        for part in parts[:-1]:
            next_node = node.get(part)
            if not isinstance(next_node, MutableMapping):
                next_node = {}
                node[part] = next_node
            node = next_node
        node[parts[-1]] = value

    # ------------------------------------------------------------------
    # database helpers
    # ------------------------------------------------------------------
    def database_config(self, profile: Optional[str] = None) -> DatabaseConfig:
        base = self.get("database", {}) or {}
        if profile:
            profiles = self.get("database_profiles", {}) or {}
            profile_conf = profiles.get(profile, {})
            merged = {**base, **profile_conf}
        else:
            merged = base
        return DatabaseConfig.from_mapping(merged)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, path: Optional[os.PathLike[str] | str] = None) -> None:
        target = Path(path) if path else self._path
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(dict(self._data), handle, indent=2, sort_keys=False)

    def create_sample(self, path: os.PathLike[str] | str) -> None:
        Path(path).write_text(
            yaml.safe_dump(dict(self._data), indent=2, sort_keys=False),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # environment integration
    # ------------------------------------------------------------------
    def apply_environment_overrides(self) -> None:
        env_map = {
            "DB_HOST": "database.host",
            "DB_PORT": "database.port",
            "DB_NAME": "database.database",
            "DB_USER": "database.user",
            "DB_PASSWORD": "database.password",
            "DB_SSLMODE": "database.sslmode",
            "DB_CONNECT_TIMEOUT": "database.connect_timeout",
            "PGAPPNAME": "database.application_name",
            "GLASSNODE_API_KEY": "services.glassnode.api_key",
            "GLASSNODE_BASE_URL": "services.glassnode.base_url",
        }
        for env_key, target in env_map.items():
            value = os.getenv(env_key)
            if value is None:
                continue
            if target.endswith("port") or target.endswith("connect_timeout"):
                try:
                    value = int(value)
                except ValueError:
                    LOGGER.warning("Environment variable %s could not be coerced to int", env_key)
                    continue
            self.set(target, value)

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def validate(self) -> ValidationReport:
        report = ValidationReport()
        db_conf = self.get("database", {})
        for key in ("host", "port", "database", "user"):
            if not db_conf or key not in db_conf or db_conf[key] in {None, ""}:
                report.errors.append(f"database.{key} is required")
                report.valid = False
        if db_conf and str(db_conf.get("port", "")).isdigit() is False:
            report.errors.append("database.port must be numeric")
            report.valid = False
        services = self.get("services", {}) or {}
        glassnode = services.get("glassnode", {}) if isinstance(services, Mapping) else {}
        if glassnode and not glassnode.get("api_key"):
            report.warnings.append("services.glassnode.api_key is not set; some downloads may fail")
        return report


__all__ = ["ConfigManager", "DatabaseConfig", "ValidationReport"]
