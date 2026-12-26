from __future__ import annotations

import json

import httpx
import pytest
from helpers import chat_response

from routeway import Routeway
from routeway.cache import make_cache
from routeway.cache.memory import MemoryCache
from routeway.cache.redis import RedisCache
from routeway.exceptions import ConfigError
from routeway.types import CacheConfig, RoutewayConfig


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def setex(self, key: str, time: int, value: str) -> None:
        del time
        self.store[key] = value

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.store.pop(key, None)

    def keys(self, pattern: str) -> list[str]:
        prefix = pattern.rstrip("*")
        return [key for key in self.store if key.startswith(prefix)]


def test_second_complete_is_cache_hit(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("hello", model="x"))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        first = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            tags={"tenant": "acme"},
        )
        spend = rw.ledger.total
        second = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            tags={"tenant": "acme"},
        )
        assert first.cache_hit is False
        assert second.cache_hit is True
        assert second.route_reason == "cache"
        assert second.text == first.text
        assert second.model_alias == first.model_alias
        assert second.request_id != first.request_id
        assert calls["n"] == 1
        assert rw.ledger.total == spend
    finally:
        rw.close()


def test_different_tenant_does_not_hit(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("hello", model="x"))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            tags={"tenant": "acme"},
        )
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
            tags={"tenant": "other"},
        )
        assert calls["n"] == 2
    finally:
        rw.close()


def test_pin_and_auto_do_not_share_key(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("hello", model="x"))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        rw.complete(messages=[{"role": "user", "content": "hi"}])
        # auto may also call the decision model before the completion
        assert calls["n"] >= 2
    finally:
        rw.close()


def test_lru_evicts_oldest() -> None:
    cache = MemoryCache(max_entries=1, ttl_seconds=60)
    cache.set("a", {"text": "one"})
    cache.set("b", {"text": "two"})
    assert cache.get("a") is None
    assert cache.get("b") == {"text": "two"}


def test_ttl_expires_with_fake_clock() -> None:
    clock = FakeClock()
    cache = MemoryCache(max_entries=8, ttl_seconds=10, clock=clock)
    cache.set("a", {"text": "one"})
    assert cache.get("a") == {"text": "one"}
    clock.advance(10)
    assert cache.get("a") is None


def test_redis_backend_roundtrip() -> None:
    fake = FakeRedis()
    cache = RedisCache(fake, ttl_seconds=30)
    cache.set("k", {"text": "from-redis"})
    assert cache.get("k") == {"text": "from-redis"}
    assert any(key.endswith("k") for key in fake.store)
    cache.clear()
    assert cache.get("k") is None


@pytest.mark.asyncio
async def test_astream_is_not_cached(example_config: RoutewayConfig) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        payload = json.loads(request.content)
        model = payload["model"]
        if payload.get("stream"):
            delta = '{"delta": {"content": "s"}}'
            body = f'data: {{"model": "{model}", "choices": [{delta}]}}\n\ndata: [DONE]\n\n'
            return httpx.Response(
                200,
                content=body.encode(),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(200, json=chat_response("hello", model=model))

    async with Routeway(example_config, transport=httpx.MockTransport(handler)) as rw:
        await rw.acomplete(
            messages=[{"role": "user", "content": "stream-me"}],
            model="llama-light",
        )
        async for _delta in rw.astream(
            messages=[{"role": "user", "content": "stream-me"}],
            model="llama-light",
        ):
            pass
        assert calls["n"] == 2


def test_redis_backend_requires_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)
    with pytest.raises(ConfigError, match="redis"):
        make_cache(CacheConfig(backend="redis"))


def test_injected_redis_client(example_config: RoutewayConfig) -> None:
    payload = example_config.model_dump()
    payload["cache"] = {"enabled": True, "backend": "redis"}
    config = RoutewayConfig.model_validate(payload)
    fake = FakeRedis()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("hello", model="x"))

    rw = Routeway(config, transport=httpx.MockTransport(handler), redis_client=fake)
    try:
        first = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        second = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert first.cache_hit is False
        assert second.cache_hit is True
        assert calls["n"] == 1
        assert fake.store
    finally:
        rw.close()
