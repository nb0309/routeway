from __future__ import annotations

import pytest

from routeway import NoCandidateError, Routeway
from routeway.registry import ModelRegistry
from routeway.routing import ENV_MODEL, build_fallback_chain, select_auto
from routeway.types import Message, RoutewayConfig


def test_cheapest_picks_lowest_output_price(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    spec, reason, _ = select_auto(
        registry,
        goal="cheapest",
        messages=[Message(role="user", content="hi")],
    )
    assert spec.alias == "llama-light"
    assert reason == "auto:cheapest"


def test_best_picks_heavy(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    spec, reason, _ = select_auto(
        registry,
        goal="best",
        messages=[Message(role="user", content="prove it")],
    )
    assert spec.alias == "glm-heavy"
    assert spec.tier.value == "heavy"
    assert reason == "auto:best"


def test_fastest_picks_highest_weight_light(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    spec, _, _ = select_auto(
        registry,
        goal="fastest",
        messages=[Message(role="user", content="go")],
    )
    assert spec.alias == "llama-light"
    assert spec.weight == 1.0


def test_disabled_skipped(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    spec, _, rejections = select_auto(
        registry,
        goal="best",
        messages=[Message(role="user", content="x")],
    )
    assert spec.alias != "gpt-4.1"
    assert rejections["gpt-4.1"] == "disabled"


def test_max_cost_filters(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    with pytest.raises(NoCandidateError) as exc:
        select_auto(
            registry,
            goal="cheapest",
            messages=[Message(role="user", content="hello world " * 50)],
            max_cost_usd=1e-12,
        )
    assert exc.value.rejections
    assert any("exceeds max_cost_usd" in msg for msg in exc.value.rejections.values())


def test_json_capability_filter(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    registry.add_model(
        "chat-only",
        "openai/chat-only",
        base_url="http://localhost/v1",
        capabilities=["chat"],
        pricing={"input_per_mtok": 0.001, "output_per_mtok": 0.001},
    )
    spec, _, rejections = select_auto(
        registry,
        goal="cheapest",
        messages=[Message(role="user", content="json please")],
        require_json=True,
    )
    assert spec.alias != "chat-only"
    assert rejections["chat-only"] == "missing capability: json"


def test_precedence_call_beats_pin_beats_env_beats_use(
    example_config: RoutewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rw = Routeway(example_config)
    try:
        rw.use("glm-heavy")
        monkeypatch.setenv(ENV_MODEL, "qwen-light")
        assert rw.resolve_model() == "qwen-light"
        with rw.pin("llama-light"):
            assert rw.resolve_model() == "llama-light"
            assert rw.resolve_model("glm-heavy") == "glm-heavy"
        assert rw.resolve_model() == "qwen-light"
    finally:
        rw.close()


def test_use_beats_yaml_when_env_unset(
    example_config: RoutewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_MODEL, raising=False)
    rw = Routeway(example_config)
    try:
        assert rw.resolve_model() == "auto"
        rw.use("glm-heavy")
        assert rw.resolve_model() == "glm-heavy"
        rw.use("auto")
        assert rw.resolve_model() == "auto"
    finally:
        rw.close()


def test_build_fallback_chain_order(example_config: RoutewayConfig) -> None:
    registry = ModelRegistry(example_config)
    llama = registry.get("llama-light")
    chain = build_fallback_chain(
        registry,
        llama,
        per_call=["glm-heavy"],
        allow=True,
        max_retries=3,
        escalate_weak_light_to_heavy=True,
    )
    assert [spec.alias for spec in chain] == ["llama-light", "glm-heavy", "qwen-light"]
