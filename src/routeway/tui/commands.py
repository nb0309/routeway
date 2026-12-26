"""Slash-command catalog and execution for the interactive session."""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass
from pathlib import Path

from routeway.cli import run_line
from routeway.config import CONFIG_FILENAME, load_yaml
from routeway.exceptions import ConfigError

CLI_COMMANDS = frozenset(
    {
        "init",
        "add",
        "remove",
        "disable",
        "enable",
        "use",
        "fallback",
        "list",
        "show",
        "check",
        "route",
        "models",
        "lb",
        "eval",
        "usage",
    }
)

SESSION_COMMANDS = frozenset({"help", "quit", "exit", "q", "config", "reload"})

SLASH_CATALOG: tuple[tuple[str, str], ...] = (
    ("/help", "List slash commands"),
    ("/show", "Print the active config (add --stored to omit defaults)"),
    ("/list", "Model table (add --enabled for live models only)"),
    ("/check", "Validate YAML and keys (add --offline to skip pings)"),
    ("/add", "Register a model: /add alias provider/model-id [--tier light]"),
    ("/remove", "Remove a model"),
    ("/enable", "Enable a model"),
    ("/disable", "Disable a model"),
    ("/use", "Set default_model (alias or auto)"),
    ("/fallback", "Set fallback chain: /fallback alias m1 m2"),
    ("/route test", 'Dry-run routing: /route test "prompt"'),
    ("/lb show", "Show load-balancing settings"),
    ("/lb set", "Set strategy: weighted_round_robin | least_latency | least_in_flight"),
    ("/usage", "Spend from the SQLite trace sink"),
    ("/init", "Create another yaml: /init staging.yaml --yes"),
    ("/config", "Show or switch the active config file"),
    ("/reload", "Re-read the active yaml from disk"),
    ("/quit", "Leave the session"),
)


@dataclass
class SlashResult:
    code: int
    text: str
    quit: bool = False
    new_config: Path | None = None


def slash_names() -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for command, _help in SLASH_CATALOG:
        token = command.split()[0]
        if token not in seen:
            names.append(token)
            seen.add(token)
    return names


def help_text() -> str:
    width = max(len(name) for name, _ in SLASH_CATALOG)
    lines = ["Slash commands (same flags as the one-shot CLI):", ""]
    for name, help_ in SLASH_CATALOG:
        lines.append(f"  {name.ljust(width)}  {help_}")
    lines.append("")
    lines.append("A second yaml is not auto-discovered. Use /config PATH or --config.")
    return "\n".join(lines) + "\n"


def status_line(config_path: Path | None) -> str:
    if config_path is None or not config_path.is_file():
        return "no config · run /init --yes"
    try:
        config = load_yaml(config_path)
    except ConfigError as exc:
        return f"{config_path} · invalid: {exc}"
    enabled = sum(1 for spec in config.models.values() if spec.enabled)
    return (
        f"{config_path} · default_model={config.default_model} · {enabled} enabled"
    )


def execute_slash(line: str, *, config: Path | None) -> SlashResult:
    raw = line.strip()
    if not raw:
        return SlashResult(0, "")
    if raw.startswith("/"):
        raw = raw[1:]
    try:
        parts = shlex.split(raw, posix=True)
    except ValueError as exc:
        return SlashResult(1, f"error: {exc}\n")
    if not parts:
        return SlashResult(0, "")

    name = parts[0].lower()
    rest = parts[1:]

    if name in {"quit", "exit", "q"}:
        return SlashResult(0, "", quit=True)
    if name == "help":
        return SlashResult(0, help_text())
    if name == "config":
        return _cmd_config(rest, config)
    if name == "reload":
        return _cmd_reload(config)
    if name not in CLI_COMMANDS:
        return SlashResult(1, f"unknown command: /{name}\nType /help for commands.\n")

    inject = config if name != "init" else None
    code, text = run_line(parts, config=inject)
    result = SlashResult(code, text)
    if name == "init" and code == 0:
        dest = _init_dest_from_parts(rest)
        if dest.is_file():
            result.new_config = dest.resolve()
    return result


def _cmd_config(rest: list[str], current: Path | None) -> SlashResult:
    if not rest:
        if current is None:
            return SlashResult(1, "no config selected. /init --yes or /config PATH\n")
        return SlashResult(0, f"{current.resolve()}\n")
    path = Path(rest[0]).expanduser()
    if not path.is_file():
        return SlashResult(1, f"error: Config not found: {path}\n")
    resolved = path.resolve()
    return SlashResult(0, f"using {resolved}\n", new_config=resolved)


def _cmd_reload(current: Path | None) -> SlashResult:
    if current is None or not current.is_file():
        return SlashResult(1, "no config to reload. /init --yes or /config PATH\n")
    try:
        load_yaml(current)
    except ConfigError as exc:
        return SlashResult(1, f"error: {exc}\n")
    return SlashResult(0, f"reloaded {current.resolve()}\n")


def _init_dest_from_parts(rest: list[str]) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("path", nargs="?")
    parser.add_argument("--output")
    parser.add_argument("--config")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--force", action="store_true")
    ns, _unknown = parser.parse_known_args(rest)
    explicit = ns.config or ns.output or ns.path
    return Path(explicit or CONFIG_FILENAME)
