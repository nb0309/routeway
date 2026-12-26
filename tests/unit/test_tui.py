from __future__ import annotations

from pathlib import Path

import pytest

from routeway.tui.commands import execute_slash, help_text, status_line


def test_quit_and_exit_set_flag() -> None:
    for line in ("/quit", "/exit", "/q"):
        result = execute_slash(line, config=None)
        assert result.quit is True
        assert result.code == 0


def test_unknown_slash_is_stable() -> None:
    result = execute_slash("/nope", config=None)
    assert result.code == 1
    assert "unknown command: /nope" in result.text
    assert "/help" in result.text


def test_help_lists_show_and_config() -> None:
    text = help_text()
    assert "/show" in text
    assert "/config" in text
    result = execute_slash("/help", config=None)
    assert result.code == 0
    assert "/list" in result.text


def test_config_switch_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "staging.yaml"
    dest.write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    missing = execute_slash("/config missing.yaml", config=None)
    assert missing.code == 1
    assert "Config not found" in missing.text

    switched = execute_slash(f"/config {dest.as_posix()}", config=None)
    assert switched.code == 0
    assert switched.new_config == dest.resolve()
    assert "using" in switched.text

    shown = execute_slash("/config", config=dest)
    assert shown.code == 0
    assert str(dest.resolve()) in shown.text


def test_show_via_slash_uses_session_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "routeway.yaml").write_text(
        "default_model: auto\nmodels: {}\n", encoding="utf-8"
    )
    other = tmp_path / "other.yaml"
    other.write_text(
        "default_model: auto\nmodels:\n  session-only:\n    target: openai/x\n    base_url: http://x/v1\n",
        encoding="utf-8",
    )
    result = execute_slash("/list", config=other)
    assert result.code == 0
    assert "session-only" in result.text


def test_reload_and_status(tmp_path: Path) -> None:
    dest = tmp_path / "routeway.yaml"
    dest.write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    assert "no config" in status_line(None)
    assert "default_model=auto" in status_line(dest)
    assert "0 enabled" in status_line(dest)
    reloaded = execute_slash("/reload", config=dest)
    assert reloaded.code == 0
    assert "reloaded" in reloaded.text
    assert execute_slash("/reload", config=None).code == 1
