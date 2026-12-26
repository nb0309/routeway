from __future__ import annotations

import httpx
import pytest
from helpers import chat_response

from routeway import BudgetExceeded, Routeway
from routeway.types import RoutewayConfig


def _priced(config: RoutewayConfig, **budget: object) -> RoutewayConfig:
    payload = config.model_dump()
    payload["cache"] = {"enabled": False}
    payload["budget"] = budget
    return RoutewayConfig.model_validate(payload)


def test_cache_hit_still_returns_under_hard_cap(example_config: RoutewayConfig) -> None:
    payload = example_config.model_dump()
    payload["budget"] = {"hard_cap_usd": 1e-12}
    config = RoutewayConfig.model_validate(payload)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("ok", model="x"))

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        first = rw.complete(
            messages=[{"role": "user", "content": "hi"}], model="llama-light"
        )
        second = rw.complete(
            messages=[{"role": "user", "content": "hi"}], model="llama-light"
        )
        assert first.cache_hit is False
        assert second.cache_hit is True
        assert second.text == first.text
        assert calls["n"] == 1
    finally:
        rw.close()


def test_hard_cap_blocks_second_call(example_config: RoutewayConfig) -> None:
    config = _priced(example_config, hard_cap_usd=1e-12)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=chat_response("ok", model="x"))

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        first = rw.complete(
            messages=[{"role": "user", "content": "hi"}], model="llama-light"
        )
        assert first.cost_usd is not None and first.cost_usd > 0
        with pytest.raises(BudgetExceeded) as exc:
            rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert exc.value.hard_cap_usd == 1e-12
        assert calls["n"] == 1
    finally:
        rw.close()


def test_soft_cap_marks_second_and_callback(example_config: RoutewayConfig) -> None:
    config = _priced(example_config, soft_cap_usd=1.2e-6)
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_response("ok", model="x"))

    rw = Routeway(
        config,
        transport=httpx.MockTransport(handler),
        on_budget=seen.append,
    )
    try:
        first = rw.complete(
            messages=[{"role": "user", "content": "one"}], model="llama-light"
        )
        assert first.budget_state == "ok"
        assert seen == []
        second = rw.complete(
            messages=[{"role": "user", "content": "two"}], model="llama-light"
        )
        assert second.budget_state == "soft_exceeded"
        assert seen
        assert rw.ledger.snapshot()["by_model"]["llama-light"] == pytest.approx(
            rw.ledger.total
        )
    finally:
        rw.close()


def test_unpriced_does_not_count(example_config: RoutewayConfig) -> None:
    config = _priced(example_config, hard_cap_usd=1e-12)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "x", "choices": [{"message": {"content": "hi"}}]},
        )

    rw = Routeway(config, transport=httpx.MockTransport(handler))
    try:
        rw.add_model("free", "openai/free", base_url="http://localhost/v1")
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="free",
            allow_fallback=False,
        )
        assert rw.ledger.total == 0.0
        rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="free",
            allow_fallback=False,
        )
    finally:
        rw.close()
