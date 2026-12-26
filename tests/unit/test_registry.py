from __future__ import annotations

import pytest

from routeway import ConfigError, Routeway, UnknownModelError
from routeway.registry import ModelRegistry
from routeway.types import RoutewayConfig


def test_add_remove_disable(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    registry.add_model(
        "local-vllm",
        "openai/my-model",
        base_url="http://localhost:8000/v1",
        fallback_to=["llama-light"],
    )
    assert registry.get("local-vllm").base_url == "http://localhost:8000/v1"
    registry.disable_model("qwen-light")
    enabled = {spec.alias for spec in registry.list_enabled()}
    assert "qwen-light" not in enabled
    assert "llama-light" in enabled
    registry.enable_model("qwen-light")
    assert registry.get("qwen-light").enabled is True
    registry.remove_model("local-vllm")
    with pytest.raises(UnknownModelError):
        registry.get("local-vllm")


def test_set_fallback_and_skip_disabled(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    registry.set_fallback("llama-light", ["qwen-light", "glm-heavy"])
    registry.disable_model("qwen-light")
    chain = registry.resolve_fallback_chain("llama-light")
    assert chain == ["glm-heavy"]


def test_remove_cleans_fallback_pointers(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    registry.remove_model("qwen-light")
    assert "qwen-light" not in registry.get("llama-light").fallback_to


def test_unknown_fallback_on_add_raises(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    with pytest.raises(ConfigError):
        registry.add_model("ghost", "openai/x", fallback_to=["does-not-exist"])


def test_client_mutators_delegate(example_config: RoutewayConfig) -> None:
    rw = Routeway(example_config)
    try:
        rw.add_model("extra", "openai/extra", base_url="http://127.0.0.1/v1")
        rw.disable_model("extra")
        assert rw.registry.get("extra").enabled is False
        rw.remove_model("extra")
        with pytest.raises(UnknownModelError):
            rw.registry.get("extra")
    finally:
        rw.close()
