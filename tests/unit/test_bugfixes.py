from __future__ import annotations

import json

import httpx
import pytest
from helpers import chat_response

from routeway import AllAttemptsFailed, ConfigError, Routeway, UnknownModelError
from routeway.circuit import CircuitBreaker
from routeway.config import load_yaml
from routeway.jsonutil import loads_jsonish
from routeway.providers.openai_compat import parse_chat_response
from routeway.routing import build_fallback_chain, ensure_known, fallback_allowed
from routeway.types import CircuitBreakerConfig, FallbackConfig, RoutewayConfig


def test_tool_call_only_response_is_not_empty() -> None:
    result = parse_chat_response(
        {
            "model": "gpt",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
        }
    )
    assert result.text == ""
    assert result.tool_calls[0].name == "lookup"


def test_complete_returns_tool_calls(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        fmt = payload.get("response_format")
        assert fmt is None or fmt["type"] == "json_object"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"q":"hi"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            },
        )

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="glm-heavy",
            extra={"tools": [{"type": "function", "function": {"name": "lookup"}}]},
        )
        assert res.tool_calls[0].name == "lookup"
        assert res.text == ""
    finally:
        rw.close()


def test_response_format_forwarded(example_config: RoutewayConfig) -> None:
    seen: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload.get("response_format"))
        return httpx.Response(
            200,
            json=chat_response('{"ok": true}', model=payload["model"]),
        )

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            response_format="json",
        )
        assert seen[0] == {"type": "json_object"}
    finally:
        rw.close()


def test_json_fences_parse() -> None:
    assert loads_jsonish('```json\n{"a": 1}\n```') == {"a": 1}


def test_fallback_enabled_false_when_pinned() -> None:
    cfg = FallbackConfig(enabled=False, allow_fallback_when_pinned=True)
    assert fallback_allowed(cfg, pinned=True, allow_fallback=None) is False
    assert fallback_allowed(cfg, pinned=True, allow_fallback=True) is True


def test_disabled_model_cannot_be_pinned(example_config: RoutewayConfig) -> None:
    rw = Routeway(example_config)
    try:
        with pytest.raises(UnknownModelError, match="disabled"):
            rw.complete(messages=[{"role": "user", "content": "hi"}], model="gpt-4.1")
        with pytest.raises(UnknownModelError, match="disabled"):
            ensure_known(rw.registry, "gpt-4.1")
    finally:
        rw.close()


def test_heavy_slot_reserved_with_many_light_models() -> None:
    config = RoutewayConfig.model_validate(
        {
            "fallback": {"max_retries": 2, "escalate_weak_light_to_heavy": True},
            "models": {
                "a": {"target": "openai/a", "tier": "light", "base_url": "http://x/v1"},
                "b": {"target": "openai/b", "tier": "light", "base_url": "http://x/v1"},
                "c": {"target": "openai/c", "tier": "light", "base_url": "http://x/v1"},
                "h": {"target": "openai/h", "tier": "heavy", "base_url": "http://x/v1"},
            },
        }
    )
    rw = Routeway(config)
    try:
        chain = build_fallback_chain(
            rw.registry,
            rw.registry.get("a"),
            max_retries=2,
            escalate_weak_light_to_heavy=True,
        )
        aliases = [spec.alias for spec in chain]
        assert aliases[0] == "a"
        assert "h" in aliases
        assert len(chain) == 3
    finally:
        rw.close()


def test_probe_released_on_429() -> None:
    clock = {"t": 0.0}
    breaker = CircuitBreaker(clock=lambda: clock["t"])
    cfg = CircuitBreakerConfig(failure_threshold=1, cooldown_seconds=10)
    breaker.note_failure("llama", cfg)
    clock["t"] = 10
    assert breaker.acquire("llama", cfg) is True
    breaker.release_probe("llama")
    assert breaker.acquire("llama", cfg) is True


def test_typo_config_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "routeway.yaml"
    path.write_text("default_model: auto\ngaurdrails: {}\nmodels: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Extra inputs|gaurdrails"):
        load_yaml(path)


def test_sink_error_does_not_fail_request(example_config: RoutewayConfig) -> None:
    def boom(_event: dict[str, object]) -> None:
        raise RuntimeError("sink down")

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=chat_response("ok", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler), on_trace=boom)
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.text.startswith("ok")
    finally:
        rw.close()


def test_failed_trace_keeps_attempts(example_config: RoutewayConfig) -> None:
    traces: list[dict[str, object]] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    rw = Routeway(
        example_config,
        transport=httpx.MockTransport(handler),
        on_trace=traces.append,
    )
    try:
        with pytest.raises(AllAttemptsFailed):
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="llama-light",
                allow_fallback=False,
            )
        assert traces
        assert traces[-1]["attempts"]
        assert traces[-1]["attempts"][0]["success"] is False
    finally:
        rw.close()


def test_disable_model_invalidates_cache(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=chat_response("ok", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="qwen-light")
        rw.disable_model("llama-light")
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="qwen-light")
        assert calls["n"] == 2
    finally:
        rw.close()


def test_cache_false_skips_store(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=chat_response("ok", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            cache=False,
        )
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert calls["n"] == 2
    finally:
        rw.close()
