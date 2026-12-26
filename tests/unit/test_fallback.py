from __future__ import annotations

import json

import httpx
import pytest
from helpers import chat_response

from routeway import AllAttemptsFailed, Routeway
from routeway.types import RoutewayConfig


def _model_from(request: httpx.Request) -> str:
    return json.loads(request.content)["model"]


def test_fallback_on_500(example_config: RoutewayConfig) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        calls.append(model)
        if model.endswith("Meta-Llama-3.1-8B-Instruct-Turbo"):
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=chat_response("recovered", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.text == "recovered"
        assert res.model_alias == "qwen-light"
        assert res.attempts[0].success is False
        assert res.attempts[0].status_code == 500
        assert res.attempts[1].success is True
        assert len(calls) == 2
    finally:
        rw.close()


def test_empty_content_retries(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        if "Meta-Llama" in model:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "   "}}], "model": model},
            )
        return httpx.Response(200, json=chat_response("filled", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.text == "filled"
        assert res.model_alias == "qwen-light"
    finally:
        rw.close()


def test_allow_fallback_false(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "nope"})

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed) as exc:
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="llama-light",
                allow_fallback=False,
            )
        assert len(exc.value.attempts) == 1
    finally:
        rw.close()


def test_401_does_not_fallback(example_config: RoutewayConfig) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed) as exc:
            rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert exc.value.attempts[0].status_code == 401
        assert len(calls) == 1
    finally:
        rw.close()


def test_timeout_fallback(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        if "Meta-Llama" in model:
            raise httpx.TimeoutException("slow")
        return httpx.Response(200, json=chat_response("after-timeout", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.text == "after-timeout"
        assert "timeout" in (res.attempts[0].error or "")
    finally:
        rw.close()


def _with_fallback(config: RoutewayConfig, **updates: object) -> RoutewayConfig:
    payload = config.model_dump()
    payload["fallback"] = {**payload.get("fallback", {}), **updates}
    payload["cache"] = {"enabled": False}
    return RoutewayConfig.model_validate(payload)


def test_per_call_fallback_before_yaml(example_config: RoutewayConfig) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        calls.append(model)
        if "Meta-Llama" in model:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=chat_response("from-glm", model=model))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            fallback=["glm-heavy"],
        )
        assert res.model_alias == "glm-heavy"
        assert "Qwen" not in calls[1]
        assert "GLM" in calls[1]
    finally:
        rw.close()


def test_empty_fallback_to_same_tier_then_heavy() -> None:
    config = RoutewayConfig.model_validate(
        {
            "models": {
                "alpha": {
                    "target": "openai/alpha",
                    "tier": "light",
                    "base_url": "http://localhost/v1",
                },
                "beta": {
                    "target": "openai/beta",
                    "tier": "light",
                    "base_url": "http://localhost/v1",
                },
                "heavy": {
                    "target": "openai/heavy",
                    "tier": "heavy",
                    "base_url": "http://localhost/v1",
                },
            }
        }
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        calls.append(model)
        if model in {"alpha", "beta"}:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=chat_response("ok", model=model))

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="alpha")
        assert res.model_alias == "heavy"
        assert calls == ["alpha", "beta", "heavy"]
    finally:
        rw.close()


def test_max_retries_zero_stays_on_primary(example_config: RoutewayConfig) -> None:
    config = _with_fallback(example_config, max_retries=0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed) as exc:
            rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert len(exc.value.attempts) == 1
    finally:
        rw.close()


def test_retry_on_without_server_error_stops(example_config: RoutewayConfig) -> None:
    config = _with_fallback(example_config, retry_on=["timeout"])
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(_model_from(request))
        return httpx.Response(500, json={"error": "boom"})

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed):
            rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert len(calls) == 1
    finally:
        rw.close()


def test_circuit_skips_then_probes(example_config: RoutewayConfig) -> None:
    from routeway.circuit import CircuitBreaker

    config = _with_fallback(
        example_config,
        circuit_breaker={"failure_threshold": 2, "cooldown_seconds": 10},
    )
    llama_fail = True
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        calls.append(model)
        if "Meta-Llama" in model and llama_fail:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=chat_response("ok", model=model))

    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    rw._circuit = CircuitBreaker(clock=now)
    try:
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert sum("Meta-Llama" in item for item in calls) == 2
        calls.clear()
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.attempts[0].error == "circuit open"
        assert not any("Meta-Llama" in item for item in calls)
        assert res.model_alias == "qwen-light"
        clock["t"] = 10.0
        llama_fail = False
        calls.clear()
        probed = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert probed.model_alias == "llama-light"
        assert any("Meta-Llama" in item for item in calls)
    finally:
        rw.close()


def test_light_empty_escalates_to_heavy() -> None:
    config = RoutewayConfig.model_validate(
        {
            "fallback": {"escalate_weak_light_to_heavy": True, "max_retries": 2},
            "models": {
                "tiny": {
                    "target": "openai/tiny",
                    "tier": "light",
                    "base_url": "http://localhost/v1",
                },
                "big": {
                    "target": "openai/big",
                    "tier": "heavy",
                    "base_url": "http://localhost/v1",
                },
            },
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        model = _model_from(request)
        if model == "tiny":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "   "}}], "model": model},
            )
        return httpx.Response(200, json=chat_response("heavy-ok", model=model))

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="tiny")
        assert res.text == "heavy-ok"
        assert res.model_alias == "big"
    finally:
        rw.close()
