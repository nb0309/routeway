from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping

import httpx
import pytest
from helpers import chat_response

from routeway import AllAttemptsFailed, Routeway
from routeway.balancer import Balancer
from routeway.providers.openai_compat import parse_retry_after
from routeway.types import ModelSpec, Pricing, RoutewayConfig


def _pricing() -> Pricing:
    return Pricing(input_per_mtok=0.1, output_per_mtok=0.1)


def _spec(
    alias: str,
    *,
    weight: float = 1.0,
    api_key_env: str | list[str] | None = "OPENAI_API_KEY",
) -> ModelSpec:
    return ModelSpec(
        alias=alias,
        target=f"openai/{alias}",
        weight=weight,
        api_key_env=api_key_env,
        base_url="http://localhost/v1",
        tier="light",
        pricing=_pricing(),
    )


def _two_light(
    *,
    weights: tuple[float, float] = (1.0, 0.0),
    strategy: str = "weighted_round_robin",
    extra: Mapping[str, object] | None = None,
) -> RoutewayConfig:
    models: dict[str, object] = {
        "alpha": {
            "target": "openai/alpha",
            "tier": "light",
            "weight": weights[0],
            "base_url": "http://localhost/v1",
            "api_key_env": "OPENAI_API_KEY",
            "pricing": {"input_per_mtok": 0.1, "output_per_mtok": 0.1},
        },
        "beta": {
            "target": "openai/beta",
            "tier": "light",
            "weight": weights[1],
            "base_url": "http://localhost/v1",
            "api_key_env": "OPENAI_API_KEY",
            "pricing": {"input_per_mtok": 0.1, "output_per_mtok": 0.1},
        },
    }
    if extra:
        models.update(dict(extra))
    return RoutewayConfig.model_validate(
        {
            "default_model": "auto",
            "default_goal": "cheapest",
            "load_balancing": {"strategy": strategy},
            "cache": {"enabled": False},
            "models": models,
        }
    )


def _echo() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        return httpx.Response(200, json=chat_response(f"ok:{model}", model=model))

    return httpx.MockTransport(handler)


def test_wrr_zero_weight_never_picked() -> None:
    balancer = Balancer()
    heavy = _spec("alpha", weight=1.0)
    zero = _spec("beta", weight=0.0)
    aliases = [balancer.pick_model([heavy, zero], "weighted_round_robin").alias for _ in range(20)]
    assert set(aliases) == {"alpha"}


def test_wrr_three_to_one_over_forty() -> None:
    balancer = Balancer()
    a = _spec("alpha", weight=3.0)
    b = _spec("beta", weight=1.0)
    aliases = [balancer.pick_model([a, b], "weighted_round_robin").alias for _ in range(40)]
    assert aliases.count("alpha") == 30
    assert aliases.count("beta") == 10


def test_auto_wrr_skips_zero_weight(echo_transport: httpx.MockTransport) -> None:
    config = _two_light(weights=(1.0, 0.0))
    rw = Routeway(config, transport=echo_transport)
    try:
        aliases = [
            rw.complete(messages=[{"role": "user", "content": "hi"}]).model_alias for _ in range(20)
        ]
        assert set(aliases) == {"alpha"}
    finally:
        rw.close()


def test_pinned_model_does_not_wrr_to_peer() -> None:
    config = _two_light(weights=(1.0, 100.0))
    rw = Routeway(config, transport=_echo())
    try:
        aliases = [
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="alpha",
            ).model_alias
            for _ in range(20)
        ]
        assert set(aliases) == {"alpha"}
    finally:
        rw.close()


def test_key_pool_429_uses_second_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RW_KEY_A", "secret-a")
    monkeypatch.setenv("RW_KEY_B", "secret-b")
    auths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        auths.append(auth)
        if auth == "Bearer secret-a":
            return httpx.Response(
                429,
                json={"error": "rate"},
                headers={"Retry-After": "60"},
            )
        return httpx.Response(200, json=chat_response("ok-b", model="pooled"))

    config = RoutewayConfig.model_validate(
        {
            "default_model": "pooled",
            "cache": {"enabled": False},
            "models": {
                "pooled": {
                    "target": "openai/pooled",
                    "base_url": "http://localhost/v1",
                    "api_key_env": ["RW_KEY_A", "RW_KEY_B"],
                }
            },
        }
    )
    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="pooled",
            allow_fallback=False,
        )
        assert res.text == "ok-b"
        assert [attempt.api_key_env for attempt in res.attempts] == ["RW_KEY_A", "RW_KEY_B"]
        assert auths == ["Bearer secret-a", "Bearer secret-b"]
    finally:
        rw.close()


def test_missing_second_env_never_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RW_KEY_A", "secret-a")
    monkeypatch.delenv("RW_KEY_B", raising=False)
    auths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auths.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json=chat_response("ok", model="pooled"))

    config = RoutewayConfig.model_validate(
        {
            "default_model": "pooled",
            "cache": {"enabled": False},
            "models": {
                "pooled": {
                    "target": "openai/pooled",
                    "base_url": "http://localhost/v1",
                    "api_key_env": ["RW_KEY_A", "RW_KEY_B"],
                }
            },
        }
    )
    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        for _ in range(8):
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="pooled",
                allow_fallback=False,
            )
        assert auths
        assert all(auth == "Bearer secret-a" for auth in auths)
    finally:
        rw.close()


def test_429_then_missing_second_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RW_KEY_A", "secret-a")
    monkeypatch.delenv("RW_KEY_B", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate"}, headers={"Retry-After": "30"})

    config = RoutewayConfig.model_validate(
        {
            "default_model": "pooled",
            "cache": {"enabled": False},
            "models": {
                "pooled": {
                    "target": "openai/pooled",
                    "base_url": "http://localhost/v1",
                    "api_key_env": ["RW_KEY_A", "RW_KEY_B"],
                }
            },
        }
    )
    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed) as exc:
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="pooled",
                allow_fallback=False,
            )
        assert exc.value.attempts[0].status_code == 429
        assert "no available API keys" in (exc.value.attempts[1].error or "")
    finally:
        rw.close()


def test_least_in_flight_picks_idle_model() -> None:
    balancer = Balancer()
    a = _spec("alpha")
    b = _spec("beta")
    balancer.acquire("alpha", "OPENAI_API_KEY")
    try:
        assert balancer.pick_model([a, b], "least_in_flight").alias == "beta"
    finally:
        balancer.release("alpha", "OPENAI_API_KEY")


@pytest.mark.asyncio
async def test_least_in_flight_overlapping_acomplete() -> None:
    class StaggerTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.first_started = asyncio.Event()
            self.second_started = asyncio.Event()
            self.release_first = asyncio.Event()
            self._n = 0
            self._lock = asyncio.Lock()

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            model = payload["model"]
            async with self._lock:
                self._n += 1
                n = self._n
            if n == 1:
                self.first_started.set()
                await self.release_first.wait()
            else:
                self.second_started.set()
            return httpx.Response(200, json=chat_response(f"ok:{model}", model=model))

    transport = StaggerTransport()
    dummy = httpx.MockTransport(
        lambda request: httpx.Response(200, json=chat_response("sync"))
    )
    config = _two_light(weights=(1.0, 1.0), strategy="least_in_flight")
    rw = Routeway(config, transport=dummy, async_transport=transport)
    try:
        first = asyncio.create_task(
            rw.acomplete(messages=[{"role": "user", "content": "hi"}])
        )
        await transport.first_started.wait()
        second = asyncio.create_task(
            rw.acomplete(messages=[{"role": "user", "content": "hi"}])
        )
        await transport.second_started.wait()
        transport.release_first.set()
        r1, r2 = await asyncio.gather(first, second)
        assert {r1.model_alias, r2.model_alias} == {"alpha", "beta"}
    finally:
        await rw.aclose()


def test_least_latency_prefers_fast_alias() -> None:
    config = _two_light(weights=(1.0, 1.0), strategy="least_latency")
    rw = Routeway(config, transport=_echo())
    try:
        rw._balancer.note_latency("alpha", "OPENAI_API_KEY", 400.0)
        res = rw.complete(messages=[{"role": "user", "content": "hi"}])
        assert res.model_alias == "beta"
        assert res.route_reason == "auto:cheapest"
    finally:
        rw.close()


def test_parse_retry_after_seconds() -> None:
    assert parse_retry_after({"Retry-After": "12"}) == 12.0
    assert parse_retry_after({"retry-after": "1.5"}) == 1.5
    assert parse_retry_after({"Retry-After": "soon"}) is None
    assert parse_retry_after(None) is None
