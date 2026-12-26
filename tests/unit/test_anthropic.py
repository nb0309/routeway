from __future__ import annotations

import json

import httpx
import pytest

from routeway import AllAttemptsFailed, Routeway
from routeway.types import RoutewayConfig


def _anthropic_config() -> RoutewayConfig:
    return RoutewayConfig.model_validate(
        {
            "default_model": "auto",
            "models": {
                "claude-heavy": {
                    "target": "anthropic/claude-sonnet-4-5",
                    "tier": "heavy",
                    "fallback_to": ["llama-light"],
                    "api_key_env": "ANTHROPIC_API_KEY",
                },
                "llama-light": {
                    "target": "openai/backup",
                    "tier": "light",
                    "base_url": "http://localhost/v1",
                    "api_key_env": "OPENAI_API_KEY",
                    "pricing": {"input_per_mtok": 0.01, "output_per_mtok": 0.01},
                },
            },
        }
    )


def _anthropic_message(text: str, *, model: str = "claude-sonnet-4-5") -> dict[str, object]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }


def test_anthropic_complete_parses_messages() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/messages")
        payload = json.loads(request.content)
        assert payload["model"] == "claude-sonnet-4-5"
        assert payload["max_tokens"] == 1024
        return httpx.Response(200, json=_anthropic_message("hello from claude"))

    rw = Routeway(_anthropic_config(), transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-heavy",
            allow_fallback=False,
        )
        assert res.text == "hello from claude"
        assert res.model_alias == "claude-heavy"
        assert res.usage.input_tokens == 4
        assert res.cost_usd is None
    finally:
        rw.close()


@pytest.mark.asyncio
async def test_anthropic_stream() -> None:
    body = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"model":"claude-sonnet-4-5",'
        '"usage":{"input_tokens":3}}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hel"}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}\n\n'
        "event: message_delta\n"
        'data: {"type":"message_delta","usage":{"output_tokens":2}}\n\n'
        "event: message_stop\n"
        'data: {"type":"message_stop"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"Content-Type": "text/event-stream"},
        )

    async with Routeway(_anthropic_config(), transport=httpx.MockTransport(handler)) as rw:
        chunks: list[str] = []
        final = None
        async for delta in rw.astream(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-heavy",
            allow_fallback=False,
        ):
            if delta.done:
                final = delta
            else:
                chunks.append(delta.text)
        assert "".join(chunks) == "hello"
        assert final is not None
        assert final.usage is not None
        assert final.usage.output_tokens == 2


def test_anthropic_500_falls_back_to_openai_compat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            return httpx.Response(500, json={"error": "boom"})
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"message": {"role": "assistant", "content": "from-openai"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    rw = Routeway(_anthropic_config(), transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-heavy",
        )
        assert res.text == "from-openai"
        assert res.model_alias == "llama-light"
        assert res.attempts[0].success is False
        assert res.attempts[0].status_code == 500
        assert res.attempts[1].success is True
    finally:
        rw.close()


def test_anthropic_401_does_not_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    rw = Routeway(_anthropic_config(), transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AllAttemptsFailed) as exc:
            rw.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-heavy",
            )
        assert exc.value.attempts[0].status_code == 401
        assert len(exc.value.attempts) == 1
    finally:
        rw.close()
