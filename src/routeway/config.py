"""YAML load/save, .env, upward discovery, and an mtime file watcher."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from routeway.exceptions import ConfigError
from routeway.types import RoutewayConfig

CONFIG_ENV = "ROUTEWAY_CONFIG"
CONFIG_FILENAME = "routeway.yaml"
DOTENV_FILENAME = ".env"
KNOWN_KEY_ENVS = (
    "OPENAI_API_KEY",
    "DEEPINFRA_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
)


def load_yaml(path: str | Path) -> RoutewayConfig:
    config_path = Path(path)
    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot read {config_path}: {exc}") from exc

    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"{config_path} must contain a mapping at the top level")

    try:
        return RoutewayConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid config in {config_path}: {exc}") from exc


def save_yaml(path: str | Path, config: RoutewayConfig) -> None:
    """Validate-equivalent dump: write a sibling `.tmp` then replace the target."""
    config_path = Path(path)
    payload = config_to_yaml_dict(config)
    # Re-validate the dump so we never persist something we cannot load.
    try:
        RoutewayConfig.model_validate(payload)
    except ValidationError as exc:
        raise ConfigError(f"Refusing to write invalid config: {exc}") from exc

    tmp = config_path.with_name(config_path.name + ".tmp")
    try:
        tmp.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        tmp.replace(config_path)
    except OSError as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise ConfigError(f"Cannot write {config_path}: {exc}") from exc


def config_to_yaml_dict(
    config: RoutewayConfig, *, include_defaults: bool = False
) -> dict[str, Any]:
    data = config.model_dump(
        mode="json",
        exclude_none=True,
        exclude_defaults=not include_defaults,
    )
    models: dict[str, Any] = {}
    for alias, spec in (data.get("models") or {}).items():
        if isinstance(spec, dict):
            spec = dict(spec)
            spec.pop("alias", None)
        models[alias] = spec
    data["models"] = models
    return data


def render_yaml(config: RoutewayConfig, *, include_defaults: bool = False) -> str:
    return yaml.safe_dump(
        config_to_yaml_dict(config, include_defaults=include_defaults),
        sort_keys=False,
        allow_unicode=True,
    )


def parse_env_file(path: str | Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError:
        return result
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            result[key] = value
    return result


def load_dotenv(start: str | Path | None = None) -> dict[str, str]:
    """Load cwd `.env` into os.environ without overriding existing keys.

    Returns detected provider keys from the merged environment.
    """
    cwd = Path(start or Path.cwd())
    env_file = cwd / DOTENV_FILENAME
    if env_file.is_file():
        for key, value in parse_env_file(env_file).items():
            if key not in os.environ:
                os.environ[key] = value
    return detected_provider_keys()


def detected_provider_keys() -> dict[str, str]:
    return {name: os.environ[name] for name in KNOWN_KEY_ENVS if os.environ.get(name)}


def discover_path(start: str | Path | None = None) -> Path | None:
    """Return the config path from `ROUTEWAY_CONFIG` or a parent-directory walk."""
    env = os.environ.get(CONFIG_ENV)
    if env:
        path = Path(env).expanduser()
        if not path.is_file():
            raise ConfigError(f"{CONFIG_ENV}={env} does not exist")
        return path.resolve()

    current = Path(start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        candidate = directory / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


class ConfigWatcher:
    """Poll `st_mtime` and invoke `on_change` after a short debounce."""

    def __init__(
        self,
        path: str | Path,
        on_change: Callable[[], None],
        *,
        interval: float = 0.2,
        debounce: float = 0.2,
    ) -> None:
        self._path = Path(path)
        self._on_change = on_change
        self._interval = interval
        self._debounce = debounce
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mtime = self._stat_mtime()
        self.last_error: BaseException | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="routeway-config-watch",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _stat_mtime(self) -> float:
        try:
            return self._path.stat().st_mtime
        except OSError:
            return 0.0

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            mtime = self._stat_mtime()
            if mtime <= self._mtime:
                continue
            self._mtime = mtime
            if self._stop.wait(self._debounce):
                return
            try:
                self._on_change()
                self.last_error = None
            except BaseException as exc:  # noqa: BLE001 — watcher must not die
                self.last_error = exc
