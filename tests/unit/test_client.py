from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from routeway import Routeway, UnknownModelError
from routeway.types import RoutewayConfig


def test_pinned_complete(gateway: Routeway) -> None:
    res = gateway.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="llama-light",
        tags={"feature": "test"},
    )
    assert res.text == "ok:meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
    assert res.model_alias == "llama-light"
    assert res.route_reason == "call"
    assert res.tags["feature"] == "test"
    assert res.usage.input_tokens == 10
    assert res.cost_usd is not None
    expected = 10 * 0.06 / 1_000_000 + 5 * 0.06 / 1_000_000
    assert res.cost_usd == pytest.approx(expected)
    assert res.attempts[0].success is True


def test_auto_complete_uses_cheapest(gateway: Routeway) -> None:
    res = gateway.complete(messages=[{"role": "user", "content": "hi"}], goal="cheapest")
    assert res.model_alias == "llama-light"
    assert res.route_reason == "auto:cheapest"


def test_unknown_alias(gateway: Routeway) -> None:
    with pytest.raises(UnknownModelError):
        gateway.complete(messages=[{"role": "user", "content": "hi"}], model="nope")


def test_unpriced_cost_is_none(
    example_config: RoutewayConfig, echo_transport: httpx.MockTransport
) -> None:
    rw = Routeway(example_config, transport=echo_transport)
    try:
        rw.add_model("free", "openai/free", base_url="http://localhost/v1")
        res = rw.complete(
            messages=[{"role": "user", "content": "hi"}], model="free", allow_fallback=False
        )
        assert res.cost_usd is None
    finally:
        rw.close()


@pytest.mark.asyncio
async def test_acomplete_and_astream(
    example_config: RoutewayConfig, echo_transport: httpx.MockTransport
) -> None:
    async with Routeway(example_config, transport=echo_transport) as rw:
        res = await rw.acomplete(
            messages=[{"role": "user", "content": "hi"}],
            model="qwen-light",
        )
        assert res.text.startswith("ok:")
        chunks: list[str] = []
        final = None
        async for delta in rw.astream(
            messages=[{"role": "user", "content": "hi"}],
            model="llama-light",
        ):
            if delta.done:
                final = delta
            else:
                chunks.append(delta.text)
        assert "".join(chunks) == "ok:meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        assert final is not None
        assert final.done is True
        assert final.model_alias == "llama-light"


def test_missing_tokens_do_not_fake_zero(example_config: RoutewayConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "x",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            },
        )

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        res = rw.complete(messages=[{"role": "user", "content": "hi"}], model="llama-light")
        assert res.usage.input_tokens is None
        assert res.cost_usd is None
    finally:
        rw.close()


def test_cli_models_list(tmp_path, capsys) -> None:
    from routeway.cli import main

    example = Path(__file__).resolve().parents[2] / "routeway.example.yaml"
    path = tmp_path / "routeway.yaml"
    path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["models", "list", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "llama-light" in out
    assert "gpt-4.1" in out
    assert main(["models", "list", "--config", str(path), "--enabled"]) == 0
    enabled_out = capsys.readouterr().out
    assert "llama-light" in enabled_out
    assert "glm-heavy" in enabled_out
