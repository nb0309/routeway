from __future__ import annotations

import json

import httpx
import pytest
from helpers import chat_response

from routeway import Routeway
from routeway.decider import (
    Decision,
    apply_confidence_gate,
    parse_decision,
    trim_for_decider,
)
from routeway.rules import has_tools, match_fast_path
from routeway.types import Message, ModelSpec, ModelTier, RoutewayConfig


def test_parse_json_object() -> None:
    decision = parse_decision('{"tier": "light", "confidence": 0.91}')
    assert decision.tier is ModelTier.LIGHT
    assert decision.confidence == pytest.approx(0.91)


def test_parse_fenced_and_difficulty_alias() -> None:
    decision = parse_decision("```json\n{\"difficulty\": \"heavy\", \"confidence\": 88}\n```")
    assert decision.tier is ModelTier.HEAVY
    assert decision.confidence == pytest.approx(0.88)


def test_parse_plain_word_and_garbage() -> None:
    assert parse_decision("this looks heavy to me").tier is ModelTier.HEAVY
    assert parse_decision("ok:Cloudflare/clef-flash").tier is None


def test_confidence_gate_fails_closed_to_heavy() -> None:
    light = Decision(tier=ModelTier.LIGHT, confidence=0.2)
    gated = apply_confidence_gate(light, 0.75)
    assert gated.tier is ModelTier.HEAVY
    unsure = Decision(tier=ModelTier.LIGHT, confidence=None)
    assert apply_confidence_gate(unsure, 0.75).tier is ModelTier.HEAVY


def test_trim_keeps_last_user_and_bounds_chars() -> None:
    messages = [
        Message(role="system", content="x" * 4000),
        Message(role="user", content="older"),
        Message(role="assistant", content="y" * 4000),
        Message(role="user", content="Summarise the call."),
    ]
    trimmed = trim_for_decider(messages, max_tokens=50)
    assert trimmed[0].role == "system"
    assert trimmed[-1].role == "user"
    assert "Summarise the call." in trimmed[-1].content
    assert len(trimmed[-1].content) <= 50 * 4


def test_tools_fast_path_and_has_tools() -> None:
    assert has_tools({"tools": [{"type": "function"}]}) is True
    assert has_tools({"tool_choice": "none"}) is False
    specs = [
        ModelSpec(alias="a", target="openai/a", tier=ModelTier.LIGHT),
        ModelSpec(alias="b", target="openai/b", tier=ModelTier.HEAVY),
    ]
    matched = match_fast_path(
        specs, [Message(role="user", content="hi")], extra={"tools": [{"type": "function"}]}
    )
    assert matched is not None
    assert matched.reason == "rule:tools"
    assert matched.tier is ModelTier.HEAVY


def test_context_fast_path_when_no_light_fits() -> None:
    heavy_only = [ModelSpec(alias="big", target="openai/big", tier=ModelTier.HEAVY)]
    matched = match_fast_path(heavy_only, [Message(role="user", content="hi")])
    assert matched is not None
    assert matched.reason == "rule:context"


def test_decide_hook_high_confidence_light(example_config: RoutewayConfig) -> None:
    def decide(messages: list[Message]) -> Decision:
        del messages
        return Decision(tier=ModelTier.LIGHT, confidence=0.99)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(200, json=chat_response("ok", model=payload["model"]))

    rw = Routeway(
        example_config,
        transport=httpx.MockTransport(handler),
        decide=decide,
    )
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], goal="cheapest")
        assert res.model_alias == "llama-light"
        assert res.route_reason == "auto:decider:light"
        assert res.decider_confidence == pytest.approx(0.99)
    finally:
        rw.close()


def test_low_confidence_light_goes_heavy(example_config: RoutewayConfig) -> None:
    def decide(messages: list[Message]) -> Decision:
        del messages
        return Decision(tier=ModelTier.LIGHT, confidence=0.1)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(200, json=chat_response("ok", model=payload["model"]))

    rw = Routeway(
        example_config,
        transport=httpx.MockTransport(handler),
        decide=decide,
    )
    try:
        res = rw.complete(messages=[{"role": "user", "content": "prove it"}])
        assert res.model_alias == "glm-heavy"
        assert res.route_reason == "auto:decider:heavy"
        assert res.decider_confidence == pytest.approx(0.1)
    finally:
        rw.close()


def test_http_decider_json_routes_heavy(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        if model == "Cloudflare/clef-flash":
            return httpx.Response(
                200,
                json=chat_response('{"tier":"heavy","confidence":0.86}', model=model),
            )
        return httpx.Response(200, json=chat_response("from-model", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "audit this"}])
        assert res.model_alias == "glm-heavy"
        assert res.route_reason == "auto:decider:heavy"
        assert res.decider_confidence == pytest.approx(0.86)
    finally:
        rw.close()


def test_unparseable_decider_falls_back_to_heuristic(
    example_config: RoutewayConfig,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(200, json=chat_response("ok", model=payload["model"]))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}], goal="cheapest"
        )
        assert res.model_alias == "llama-light"
        assert res.route_reason == "auto:cheapest"
        assert res.decider_confidence is None
    finally:
        rw.close()


def test_tools_skip_decider_and_require_capability(
    example_config: RoutewayConfig,
) -> None:
    called = {"decide": 0}

    def decide(messages: list[Message]) -> Decision:
        called["decide"] += 1
        del messages
        return Decision(tier=ModelTier.LIGHT, confidence=0.99)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(200, json=chat_response("ok", model=payload["model"]))

    rw = Routeway(
        example_config,
        transport=httpx.MockTransport(handler),
        decide=decide,
    )
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "use a tool"}],
            extra={"tools": [{"type": "function", "function": {"name": "lookup"}}]},
        )
        assert called["decide"] == 0
        assert res.model_alias == "glm-heavy"
        assert res.route_reason == "rule:tools"
    finally:
        rw.close()


def test_pin_skips_decider(example_config: RoutewayConfig) -> None:
    called = {"n": 0}

    def decide(messages: list[Message]) -> Decision:
        called["n"] += 1
        del messages
        return Decision(tier=ModelTier.HEAVY, confidence=0.99)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_response("ok", model="x"))

    rw = Routeway(
        example_config,
        transport=httpx.MockTransport(handler),
        decide=decide,
    )
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}], model="llama-light"
        )
        assert called["n"] == 0
        assert res.route_reason == "call"
    finally:
        rw.close()


def test_context_window_skips_decider() -> None:
    called = {"n": 0}

    def decide(messages: list[Message]) -> Decision:
        called["n"] += 1
        del messages
        return Decision(tier=ModelTier.LIGHT, confidence=0.99)

    config = RoutewayConfig.model_validate(
        {
            "models": {
                "tiny": {
                    "target": "openai/tiny",
                    "tier": "light",
                    "context_window": 8,
                    "base_url": "http://localhost/v1",
                    "pricing": {"input_per_mtok": 0.01, "output_per_mtok": 0.01},
                },
                "big": {
                    "target": "openai/big",
                    "tier": "heavy",
                    "context_window": 100000,
                    "base_url": "http://localhost/v1",
                    "capabilities": ["chat", "json", "tools"],
                    "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 1.0},
                },
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        return httpx.Response(200, json=chat_response("ok", model=payload["model"]))

    rw = Routeway(config, transport=httpx.MockTransport(handler), decide=decide)
    try:
        res = rw.complete(messages=[{"role": "user", "content": "word " * 80}])
        assert called["n"] == 0
        assert res.model_alias == "big"
        assert res.route_reason == "rule:context"
    finally:
        rw.close()
