from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from routeway.cli import main, run_check
from routeway.config import load_yaml
from routeway.types import RoutewayConfig


def _clear_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "DEEPINFRA_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_init_yes_no_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "routeway.yaml"
    assert main(["init", "--yes", "--output", str(dest)]) == 0
    config = load_yaml(dest)
    assert config.default_model == "auto"
    assert config.models == {}


def test_init_refuses_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_keys(monkeypatch)
    dest = tmp_path / "routeway.yaml"
    dest.write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    assert main(["init", "--yes", "--output", str(dest)]) == 1


def test_init_openai_only_enables_gpt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    dest = tmp_path / "routeway.yaml"
    assert main(["init", "--yes", "--output", str(dest)]) == 0
    config = load_yaml(dest)
    assert config.models["gpt-4.1"].enabled is True


def test_init_deepinfra_and_openai_disables_gpt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "di-test")
    dest = tmp_path / "routeway.yaml"
    assert main(["init", "--yes", "--output", str(dest)]) == 0
    config = load_yaml(dest)
    assert "llama-light" in config.models
    assert config.models["gpt-4.1"].enabled is False


def test_add_list_disable_use_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_keys(monkeypatch)
    dest = tmp_path / "routeway.yaml"
    dest.write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    assert (
        main(
            [
                "add",
                "local",
                "openai/my-model",
                "--base-url",
                "http://localhost:8000/v1",
                "--config",
                str(dest),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "add",
                "backup",
                "openai/backup",
                "--base-url",
                "http://localhost:8000/v1",
                "--config",
                str(dest),
            ]
        )
        == 0
    )
    assert main(["fallback", "local", "backup", "--config", str(dest)]) == 0
    assert main(["list", "--config", str(dest)]) == 0
    out = capsys.readouterr().out
    assert "local" in out
    assert "backup" in out
    assert main(["disable", "backup", "--config", str(dest)]) == 0
    assert load_yaml(dest).models["backup"].enabled is False
    assert main(["use", "auto", "--config", str(dest)]) == 0
    assert load_yaml(dest).default_model == "auto"
    assert main(["enable", "backup", "--config", str(dest)]) == 0
    assert load_yaml(dest).models["backup"].enabled is True


def test_add_unknown_fallback_leaves_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_keys(monkeypatch)
    dest = tmp_path / "routeway.yaml"
    original = "default_model: auto\nmodels: {}\n"
    dest.write_text(original, encoding="utf-8")
    assert (
        main(
            [
                "add",
                "ghost",
                "openai/x",
                "--base-url",
                "http://localhost/v1",
                "--fallback",
                "missing",
                "--config",
                str(dest),
            ]
        )
        == 1
    )
    assert dest.read_text(encoding="utf-8") == original


def test_check_offline_missing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    example_config: RoutewayConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from routeway.config import save_yaml

    _clear_keys(monkeypatch)
    dest = tmp_path / "routeway.yaml"
    save_yaml(dest, example_config)
    assert main(["check", "--offline", "--config", str(dest)]) == 1
    err_out = capsys.readouterr().out
    assert "missing DEEPINFRA_API_KEY" in err_out


def test_check_ping_ok(example_config: RoutewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    rows, failed = run_check(
        example_config,
        offline=False,
        transport=httpx.MockTransport(handler),
    )
    assert failed is False
    assert any(row[1].startswith("ping ") for row in rows)


def test_route_test_picks_cheapest(
    tmp_path: Path,
    example_config: RoutewayConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from routeway.config import save_yaml

    dest = tmp_path / "routeway.yaml"
    save_yaml(dest, example_config)
    assert main(["route", "test", "hello world", "--config", str(dest)]) == 0
    out = capsys.readouterr().out
    assert "llama-light" in out
    assert "auto:cheapest" in out


def test_lb_set_round_trips(
    tmp_path: Path,
    example_config: RoutewayConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from routeway.config import save_yaml

    dest = tmp_path / "routeway.yaml"
    save_yaml(dest, example_config)
    assert main(["lb", "set", "least_latency", "--config", str(dest)]) == 0
    assert load_yaml(dest).load_balancing.strategy == "least_latency"
    assert "least_latency" in capsys.readouterr().out
    assert main(["lb", "show", "--config", str(dest)]) == 0
    shown = capsys.readouterr().out
    assert "strategy: least_latency" in shown
    assert "respect_rate_limits: true" in shown


def test_lb_set_unknown_does_not_write(
    tmp_path: Path, example_config: RoutewayConfig
) -> None:
    from routeway.config import save_yaml

    dest = tmp_path / "routeway.yaml"
    save_yaml(dest, example_config)
    original = dest.read_text(encoding="utf-8")
    assert main(["lb", "set", "magic_beans", "--config", str(dest)]) == 1
    assert dest.read_text(encoding="utf-8") == original
    assert load_yaml(dest).load_balancing.strategy == "weighted_round_robin"
