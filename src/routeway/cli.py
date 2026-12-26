"""`routeway` CLI: init, registry mutators, check, and route test."""

from __future__ import annotations

import argparse
import io
import os
import sys
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import httpx

from routeway.balancer import key_env_names
from routeway.client import Routeway
from routeway.config import (
    CONFIG_FILENAME,
    detected_provider_keys,
    discover_path,
    load_dotenv,
    load_yaml,
    render_yaml,
    save_yaml,
)
from routeway.exceptions import ConfigError, RoutewayError
from routeway.providers.factory import api_key_env_for
from routeway.registry import ModelRegistry
from routeway.routing import auto_candidates, build_fallback_chain, pick_goal_winner
from routeway.rules import match_fast_path, pool_for_tier
from routeway.types import Message, ModelSpec, RoutewayConfig

_STARTER_DEEPINFRA: dict[str, dict[str, Any]] = {
    "llama-light": {
        "target": "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "tier": "light",
        "weight": 1.0,
        "fallback_to": ["qwen-light", "glm-heavy"],
        "enabled": True,
        "context_window": 128000,
        "timeout_ms": 30000,
        "api_key_env": "DEEPINFRA_API_KEY",
        "pricing": {"input_per_mtok": 0.06, "output_per_mtok": 0.06},
        "capabilities": ["chat", "json"],
    },
    "qwen-light": {
        "target": "deepinfra/Qwen/Qwen4-35B-A3B",
        "tier": "light",
        "weight": 0.5,
        "fallback_to": ["glm-heavy"],
        "enabled": True,
        "context_window": 128000,
        "timeout_ms": 30000,
        "api_key_env": "DEEPINFRA_API_KEY",
        "pricing": {"input_per_mtok": 0.10, "output_per_mtok": 0.30},
        "capabilities": ["chat", "json"],
    },
    "glm-heavy": {
        "target": "deepinfra/zai-org/GLM-5.3",
        "tier": "heavy",
        "weight": 1.0,
        "fallback_to": [],
        "enabled": True,
        "context_window": 128000,
        "timeout_ms": 60000,
        "api_key_env": "DEEPINFRA_API_KEY",
        "pricing": {"input_per_mtok": 0.50, "output_per_mtok": 1.50},
        "capabilities": ["chat", "json", "tools"],
    },
}

_STARTER_OPENAI: dict[str, Any] = {
    "target": "openai/gpt-4.1",
    "tier": "heavy",
    "weight": 0.5,
    "enabled": True,
    "context_window": 1047576,
    "timeout_ms": 60000,
    "api_key_env": "OPENAI_API_KEY",
    "pricing": {"input_per_mtok": 2.00, "output_per_mtok": 8.00},
    "capabilities": ["chat", "json", "tools"],
}

_STARTER_ANTHROPIC: dict[str, Any] = {
    "target": "anthropic/claude-sonnet-4-5",
    "tier": "heavy",
    "weight": 1.0,
    "enabled": True,
    "context_window": 200000,
    "timeout_ms": 60000,
    "api_key_env": "ANTHROPIC_API_KEY",
    "capabilities": ["chat", "json", "tools"],
}


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(argv) if argv is not None else sys.argv[1:]
    if _should_launch_tui(tokens):
        return launch_tui(tokens)
    parser = _build_parser()
    args = parser.parse_args(tokens)
    if not args.command:
        parser.print_help()
        return 1
    load_dotenv()
    try:
        return _dispatch(args, parser)
    except RoutewayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _should_launch_tui(tokens: list[str]) -> bool:
    if tokens and tokens[0] == "tui":
        return True
    if tokens:
        return False
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def _load_run_tui() -> Any:
    from routeway.tui.app import run_tui

    return run_tui


def launch_tui(tokens: list[str]) -> int:
    try:
        run_tui = _load_run_tui()
    except ImportError:
        print(
            "error: interactive CLI requires the tui extra\n  pip install routeway[tui]",
            file=sys.stderr,
        )
        return 1

    rest = tokens[1:] if tokens and tokens[0] == "tui" else tokens
    tui_parser = argparse.ArgumentParser(prog="routeway tui")
    tui_parser.add_argument("--config")
    args = tui_parser.parse_args(rest)
    config: Path | None = None
    if args.config:
        config = Path(args.config)
        if not config.is_file():
            print(f"error: Config not found: {config}", file=sys.stderr)
            return 1
    else:
        load_dotenv()
        config = discover_path()
    exit_code = run_tui(config)
    return exit_code if isinstance(exit_code, int) else 0


def run_line(argv: Sequence[str], *, config: Path | None = None) -> tuple[int, str]:
    """Run one CLI command and return ``(exit_code, captured stdout+stderr)``."""
    tokens = list(argv)
    if config is not None:
        tokens = _inject_config(tokens, config)
    parser = _build_parser()
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            args = parser.parse_args(tokens)
        except SystemExit as exc:
            code = exc.code
            if code in (None, False):
                return 0, _combine_streams(out, err)
            return (code if isinstance(code, int) else 1), _combine_streams(out, err)
        if not args.command or args.command == "tui":
            parser.print_help()
            return 1, _combine_streams(out, err)
        load_dotenv()
        try:
            code = _dispatch(args, parser)
        except RoutewayError as exc:
            print(f"error: {exc}", file=sys.stderr)
            code = 1
    return code, _combine_streams(out, err)


def _inject_config(argv: list[str], config: Path) -> list[str]:
    if not argv or argv[0] == "init" or "--config" in argv:
        return argv
    return [*argv, "--config", str(config)]


def _combine_streams(out: io.StringIO, err: io.StringIO) -> str:
    return out.getvalue() + err.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="routeway",
        description="Configure and inspect a Routeway model registry.",
    )
    sub = parser.add_subparsers(dest="command")

    init_p = sub.add_parser(
        "init",
        help="Create a config file (default: ./routeway.yaml)",
    )
    init_p.add_argument(
        "path",
        nargs="?",
        help="File to create (default: ./routeway.yaml). Use a different name for a second config.",
    )
    init_p.add_argument("--yes", action="store_true", help="Non-interactive")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing file")
    init_p.add_argument("--output", help="Alias of PATH")
    init_p.add_argument("--config", help="Alias of PATH")

    add_p = sub.add_parser("add", help="Add a model")
    add_p.add_argument("alias")
    add_p.add_argument("target")
    add_p.add_argument("--tier", default="light")
    add_p.add_argument("--weight", type=float, default=1.0)
    add_p.add_argument("--base-url")
    add_p.add_argument("--fallback", nargs="*", default=None)
    add_p.add_argument("--api-key-env")
    add_p.add_argument("--timeout-ms", type=int)
    add_p.add_argument("--config")

    remove_p = sub.add_parser("remove", help="Remove a model")
    remove_p.add_argument("alias")
    remove_p.add_argument("--config")

    disable_p = sub.add_parser("disable", help="Disable a model")
    disable_p.add_argument("alias")
    disable_p.add_argument("--config")

    enable_p = sub.add_parser("enable", help="Enable a model")
    enable_p.add_argument("alias")
    enable_p.add_argument("--config")

    use_p = sub.add_parser("use", help="Set default_model (alias or auto)")
    use_p.add_argument("alias")
    use_p.add_argument("--config")

    fallback_p = sub.add_parser("fallback", help="Set fallback chain")
    fallback_p.add_argument("alias")
    fallback_p.add_argument("models", nargs="+")
    fallback_p.add_argument("--config")

    list_p = sub.add_parser("list", help="List configured models")
    list_p.add_argument("--enabled", action="store_true")
    list_p.add_argument("--config")

    show_p = sub.add_parser(
        "show",
        help="Print the active config (resolved defaults included)",
    )
    show_p.add_argument("--config")
    show_p.add_argument(
        "--stored",
        action="store_true",
        help="Print only fields set in the file, omitting defaults",
    )

    check_p = sub.add_parser("check", help="Validate config, keys, and optionally ping")
    check_p.add_argument("--offline", action="store_true")
    check_p.add_argument("--config")

    route_p = sub.add_parser("route", help="Routing helpers")
    route_sub = route_p.add_subparsers(dest="route_cmd")
    route_test = route_sub.add_parser("test", help="Dry-run heuristic routing")
    route_test.add_argument("prompt")
    route_test.add_argument("--goal", choices=["cheapest", "fastest", "best"])
    route_test.add_argument("--config")

    models_p = sub.add_parser("models", help="Alias of list")
    models_sub = models_p.add_subparsers(dest="models_cmd")
    models_list = models_sub.add_parser("list")
    models_list.add_argument("--enabled", action="store_true")
    models_list.add_argument("--config")

    lb_p = sub.add_parser("lb", help="Load-balancing strategy")
    lb_sub = lb_p.add_subparsers(dest="lb_cmd")
    lb_set = lb_sub.add_parser("set", help="Persist load_balancing.strategy")
    lb_set.add_argument("strategy")
    lb_set.add_argument("--config")
    lb_show = lb_sub.add_parser("show", help="Show load-balancing settings")
    lb_show.add_argument("--config")

    eval_p = sub.add_parser("eval", help="Offline eval replay")
    eval_sub = eval_p.add_subparsers(dest="eval_cmd")
    eval_run = eval_sub.add_parser("run", help="Replay a JSONL dataset")
    eval_run.add_argument("dataset")
    eval_run.add_argument("--config")

    usage_p = sub.add_parser("usage", help="Show spend from the SQLite trace sink")
    usage_p.add_argument("--config")

    tui_p = sub.add_parser("tui", help="Interactive slash-command session")
    tui_p.add_argument("--config")

    return parser


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    command = args.command
    if command == "init":
        return cmd_init(args)
    if command == "add":
        return cmd_add(args)
    if command == "remove":
        return cmd_remove(args)
    if command == "disable":
        return cmd_enable(args, enabled=False)
    if command == "enable":
        return cmd_enable(args, enabled=True)
    if command == "use":
        return cmd_use(args)
    if command == "fallback":
        return cmd_fallback(args)
    if command == "list" or (command == "models" and getattr(args, "models_cmd", None) == "list"):
        return cmd_list(args)
    if command == "show":
        return cmd_show(args)
    if command == "check":
        return cmd_check(args)
    if command == "route" and getattr(args, "route_cmd", None) == "test":
        return cmd_route_test(args)
    if command == "lb" and getattr(args, "lb_cmd", None) == "set":
        return cmd_lb_set(args)
    if command == "lb" and getattr(args, "lb_cmd", None) == "show":
        return cmd_lb_show(args)
    if command == "eval" and getattr(args, "eval_cmd", None) == "run":
        return cmd_eval_run(args)
    if command == "usage":
        return cmd_usage(args)
    parser.print_help()
    return 1


def _config_flag(args: argparse.Namespace) -> str | None:
    specific = getattr(args, "config", None)
    return specific or None


def _open_config(args: argparse.Namespace) -> Path:
    explicit = _config_flag(args)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ConfigError(f"Config not found: {path}")
        return path
    found = discover_path()
    if found is None:
        raise ConfigError("No routeway.yaml found. Run `routeway init` or pass --config.")
    return found


def _mutate(path: Path, mutator: Any) -> ModelRegistry:
    original = path.read_text(encoding="utf-8") if path.exists() else None
    registry = ModelRegistry(load_yaml(path))
    try:
        mutator(registry)
        save_yaml(path, registry.config)
    except Exception:
        if original is not None:
            path.write_text(original, encoding="utf-8")
        raise
    return registry


def _init_dest(args: argparse.Namespace) -> Path:
    explicit = (
        getattr(args, "config", None)
        or getattr(args, "output", None)
        or getattr(args, "path", None)
    )
    return Path(explicit or CONFIG_FILENAME)


def cmd_init(args: argparse.Namespace) -> int:
    dest = _init_dest(args)
    if dest.exists() and not args.force:
        raise ConfigError(f"{dest} already exists (pass --force to overwrite)")

    keys = detected_provider_keys()
    interactive = not args.yes and sys.stdin.isatty()
    if interactive:
        if keys:
            print("Detected keys: " + ", ".join(sorted(keys)))
        else:
            print("No provider API keys detected in the environment or .env")
        if not _confirm(f"Write starter {dest}?", default=True):
            print("aborted")
            return 1

    models: dict[str, Any] = {}
    if "DEEPINFRA_API_KEY" in keys:
        models.update(_STARTER_DEEPINFRA)
    if "ANTHROPIC_API_KEY" in keys:
        models["claude-heavy"] = dict(_STARTER_ANTHROPIC)
    if "OPENAI_API_KEY" in keys:
        openai = dict(_STARTER_OPENAI)
        openai["enabled"] = "OPENAI_API_KEY" in keys and len(keys) == 1
        models["gpt-4.1"] = openai
        if "glm-heavy" in models:
            models["glm-heavy"] = {
                **models["glm-heavy"],
                "fallback_to": ["gpt-4.1"],
            }

    # Drop fallbacks that point at models we did not include.
    known = set(models)
    for spec in models.values():
        spec["fallback_to"] = [name for name in spec.get("fallback_to", []) if name in known]

    config = RoutewayConfig.model_validate(
        {"default_model": "auto", "default_goal": "cheapest", "models": models}
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_yaml(dest, config)
    print(f"Wrote {dest} with {len(models)} model(s).")
    if dest.name != CONFIG_FILENAME:
        print(
            f"This is not the default {CONFIG_FILENAME}. "
            f"Point commands at it with `--config {dest}` or ROUTEWAY_CONFIG."
        )
    if keys:
        print("Detected keys: " + ", ".join(sorted(keys)))
    else:
        print("No API keys found. Add models with `routeway add`.")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    path = _open_config(args)

    def mutate(registry: ModelRegistry) -> None:
        registry.add_model(
            args.alias,
            args.target,
            tier=args.tier,
            weight=args.weight,
            fallback_to=args.fallback,
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            timeout_ms=args.timeout_ms,
        )

    _mutate(path, mutate)
    print(f"added {args.alias} -> {args.target}")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    path = _open_config(args)
    _mutate(path, lambda registry: registry.remove_model(args.alias))
    print(f"removed {args.alias}")
    return 0


def cmd_enable(args: argparse.Namespace, *, enabled: bool) -> int:
    path = _open_config(args)
    if enabled:
        _mutate(path, lambda registry: registry.enable_model(args.alias))
        print(f"enabled {args.alias}")
    else:
        _mutate(path, lambda registry: registry.disable_model(args.alias))
        print(f"disabled {args.alias}")
    return 0


def cmd_use(args: argparse.Namespace) -> int:
    path = _open_config(args)
    _mutate(path, lambda registry: registry.set_default_model(args.alias))
    print(f"default_model: {args.alias}")
    return 0


def cmd_fallback(args: argparse.Namespace) -> int:
    path = _open_config(args)
    _mutate(path, lambda registry: registry.set_fallback(args.alias, list(args.models)))
    print(f"fallback {args.alias} -> {', '.join(args.models)}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    path = _open_config(args)
    config = load_yaml(path)
    include_defaults = not bool(getattr(args, "stored", False))
    print(f"# {path.resolve()}")
    sys.stdout.write(render_yaml(config, include_defaults=include_defaults))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    path = _open_config(args)
    config = load_yaml(path)
    rows = _model_rows(config, enabled_only=bool(getattr(args, "enabled", False)))
    if not rows:
        print(f"(no models)  [{path}]")
        return 0
    headers = ("ALIAS", "TARGET", "TIER", "ENABLED", "$/M OUT", "FALLBACK")
    table = [headers, *rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    print(f"# {path}")
    for row in table:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return 0


def cmd_check(
    args: argparse.Namespace,
    *,
    transport: httpx.BaseTransport | None = None,
) -> int:
    path = _open_config(args)
    config = load_yaml(path)
    rows, failed = run_check(
        config,
        offline=bool(getattr(args, "offline", False)),
        transport=transport,
    )
    for status, label, detail in rows:
        print(f"{status:<4} {label}: {detail}")
    return 1 if failed else 0


def cmd_lb_set(args: argparse.Namespace) -> int:
    path = _open_config(args)
    _mutate(path, lambda registry: registry.set_load_balancing(args.strategy))
    print(f"load_balancing.strategy: {args.strategy}")
    return 0


def cmd_lb_show(args: argparse.Namespace) -> int:
    path = _open_config(args)
    lb = load_yaml(path).load_balancing
    print(f"strategy: {lb.strategy}")
    print(f"respect_rate_limits: {str(lb.respect_rate_limits).lower()}")
    return 0


def cmd_route_test(args: argparse.Namespace) -> int:
    path = _open_config(args)
    config = load_yaml(path)
    registry = ModelRegistry(config)
    goal = args.goal or config.default_goal
    messages = [Message(role="user", content=args.prompt)]
    candidates, rejections = auto_candidates(
        registry,
        goal=goal,
        messages=messages,
    )
    fast = match_fast_path(candidates, messages)
    if fast is not None:
        spec = pick_goal_winner(pool_for_tier(candidates, fast.tier), goal)
        reason = fast.reason
        decider_note = "skipped (fast-path)"
    else:
        spec = pick_goal_winner(candidates, goal)
        reason = f"auto:{goal}"
        if config.decider.model:
            decider_note = f"would call {config.decider.model} (dry-run)"
        else:
            decider_note = "off"
    fb = config.fallback
    chain = build_fallback_chain(
        registry,
        spec,
        allow=fb.enabled,
        max_retries=fb.max_retries,
        escalate_weak_light_to_heavy=fb.escalate_weak_light_to_heavy,
    )
    extras = [item.alias for item in chain[1:]]
    print(f"chosen: {spec.alias} ({reason})")
    print(f"decider: {decider_note}")
    print(f"fallback: {', '.join(extras) if extras else '-'}")
    if rejections:
        print("skipped:")
        for alias, why in rejections.items():
            print(f"  {alias}: {why}")
    return 0


def cmd_eval_run(args: argparse.Namespace) -> int:
    from routeway.evals import run_eval

    path = _open_config(args)
    rw = Routeway.from_file(path)
    try:
        results = run_eval(rw, args.dataset)
    finally:
        rw.close()
    failed = 0
    for item in results:
        status = "PASS" if item.ok else "FAIL"
        if not item.ok:
            failed += 1
        detail = item.error or ", ".join(f"{k}={v:.0f}" for k, v in item.scores.items())
        print(f"{status:<4} {item.case_id}: {detail}")
    print(f"{len(results) - failed}/{len(results)} passed")
    return 1 if failed else 0


def cmd_usage(args: argparse.Namespace) -> int:
    from routeway.observability.sinks import make_sinks, sqlite_sink_of

    path = _open_config(args)
    config = load_yaml(path)
    sink = make_sinks(config.observability)
    sqlite = sqlite_sink_of(sink)
    if sqlite is None:
        print("error: enable observability.sinks: [sqlite] to use routeway usage", file=sys.stderr)
        sink.close()
        return 1
    snapshot = sqlite.query_usage()
    sink.close()
    print(f"total_usd: {snapshot['total_usd']:.6f}")
    print(f"count: {snapshot['count']}")
    for alias, row in snapshot["by_model"].items():
        print(f"  {alias}: {row['cost_usd']:.6f} ({row['count']} calls)")
    return 0


def run_check(
    config: RoutewayConfig,
    *,
    offline: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[tuple[str, str, str]], bool]:
    rows: list[tuple[str, str, str]] = []
    failed = False
    rows.append(("OK", "yaml", f"{len(config.models)} model(s)"))

    known = set(config.models)
    for spec in config.models.values():
        unknown = [name for name in spec.fallback_to if name not in known]
        if unknown:
            rows.append(("FAIL", spec.alias, f"unknown fallback {unknown}"))
            failed = True

    for spec in config.models.values():
        if not spec.enabled:
            continue
        names = key_env_names(spec)
        present = [name for name in names if os.environ.get(name)]
        missing = [name for name in names if name not in present]
        if names and not present:
            rows.append(("FAIL", spec.alias, f"missing {', '.join(missing)}"))
            failed = True
        elif present:
            rows.append(("OK", spec.alias, f"key {', '.join(present)}"))

    if not offline:
        rw = Routeway(config, transport=transport)
        try:
            for spec in config.models.values():
                if not spec.enabled:
                    continue
                try:
                    rw.ping(spec.alias)
                    rows.append(("OK", f"ping {spec.alias}", spec.target))
                except Exception as exc:  # noqa: BLE001 — report every ping
                    rows.append(("FAIL", f"ping {spec.alias}", str(exc)))
                    failed = True
        finally:
            rw.close()
    return rows, failed


def _model_rows(
    config: RoutewayConfig, *, enabled_only: bool
) -> list[tuple[str, str, str, str, str, str]]:
    rows: list[tuple[str, str, str, str, str, str]] = []
    for spec in config.models.values():
        if enabled_only and not spec.enabled:
            continue
        price = (
            f"{spec.pricing.output_per_mtok:g}"
            if spec.pricing is not None and spec.pricing.output_per_mtok is not None
            else "-"
        )
        rows.append(
            (
                spec.alias,
                spec.target,
                spec.tier.value,
                "yes" if spec.enabled else "no",
                price,
                ", ".join(spec.fallback_to) if spec.fallback_to else "-",
            )
        )
    return rows


def _confirm(prompt: str, *, default: bool) -> bool:
    suffix = "Y/n" if default else "y/N"
    raw = input(f"{prompt} [{suffix}]: ").strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes"}


# Imported by tests that build ModelSpec tables.
def spec_env(spec: ModelSpec) -> str | None:
    return api_key_env_for(spec)


if __name__ == "__main__":
    raise SystemExit(main())
