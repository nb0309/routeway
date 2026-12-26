from __future__ import annotations

from pathlib import Path

import pytest

from routeway import ConfigError, ModelTier, Routeway, UnknownModelError
from routeway.config import discover_path, load_dotenv, load_yaml, save_yaml


def test_example_yaml_loads(example_config) -> None:
    assert example_config.default_model == "auto"
    assert example_config.default_goal == "cheapest"
    assert "llama-light" in example_config.models
    llama = example_config.models["llama-light"]
    assert llama.alias == "llama-light"
    assert llama.provider == "deepinfra"
    assert llama.model_id == "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
    assert llama.tier is ModelTier.LIGHT
    assert llama.pricing is not None
    assert llama.pricing.output_per_mtok == 0.06
    assert example_config.models["gpt-4.1"].enabled is False
    assert example_config.decider.confidence_threshold == 0.75
    assert example_config.fallback.circuit_breaker.failure_threshold == 5


def test_unknown_fallback_alias_rejected(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(
        """
default_model: auto
models:
  a:
    target: openai/a
    fallback_to: [missing]
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown aliases"):
        load_yaml(path)


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(":\n  - not yaml", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_yaml(path)


def test_missing_file() -> None:
    with pytest.raises(ConfigError, match="Cannot read"):
        load_yaml("does-not-exist.yaml")


def test_discover_walks_parents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "routeway.yaml").write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    found = discover_path()
    assert found == tmp_path / "routeway.yaml"


def test_discover_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text("default_model: auto\nmodels: {}\n", encoding="utf-8")
    monkeypatch.setenv("ROUTEWAY_CONFIG", str(custom))
    monkeypatch.chdir(tmp_path)
    assert discover_path() == custom.resolve()


def test_discover_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTEWAY_CONFIG", "nope.yaml")
    with pytest.raises(ConfigError, match="does not exist"):
        discover_path()


def test_atomic_reload_keeps_old_on_error(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(
        """
default_model: auto
models:
  keep-me:
    target: openai/keep
    base_url: http://localhost/v1
""",
        encoding="utf-8",
    )
    rw = Routeway.from_file(path)
    try:
        assert rw.registry.get("keep-me").target == "openai/keep"
        path.write_text(
            "default_model: auto\nmodels:\n  broken:\n    fallback_to: [nope]\n", encoding="utf-8"
        )
        with pytest.raises(ConfigError):
            rw.reload()
        assert rw.registry.get("keep-me").alias == "keep-me"
        with pytest.raises(UnknownModelError):
            rw.registry.get("broken")
    finally:
        rw.close()


def test_reload_picks_up_new_model(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(
        """
default_model: auto
models:
  one:
    target: openai/one
    base_url: http://localhost/v1
""",
        encoding="utf-8",
    )
    rw = Routeway.from_file(path)
    try:
        path.write_text(
            """
default_model: auto
models:
  one:
    target: openai/one
    base_url: http://localhost/v1
  two:
    target: openai/two
    base_url: http://localhost/v1
""",
            encoding="utf-8",
        )
        rw.reload()
        assert rw.registry.get("two").model_id == "two"
    finally:
        rw.close()


def test_save_yaml_roundtrip_strips_alias(tmp_path: Path, example_config) -> None:
    path = tmp_path / "routeway.yaml"
    save_yaml(path, example_config)
    loaded = load_yaml(path)
    assert loaded.models["llama-light"].alias == "llama-light"
    raw = path.read_text(encoding="utf-8")
    assert "alias:" not in raw
    assert not path.with_name("routeway.yaml.tmp").exists()


def test_dotenv_does_not_override_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    keys = load_dotenv(tmp_path)
    assert keys["OPENAI_API_KEY"] == "from-env"


def test_dotenv_fills_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    keys = load_dotenv(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", keys["OPENAI_API_KEY"])
    assert keys["OPENAI_API_KEY"] == "from-file"
