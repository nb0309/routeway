from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from helpers import chat_response

from routeway import Routeway
from routeway.config import load_yaml
from routeway.types import RoutewayConfig

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "routeway.example.yaml"


@pytest.fixture
def example_config() -> RoutewayConfig:
    config = load_yaml(EXAMPLE)
    dumped = config.model_dump()
    dumped["observability"] = {
        "sinks": [],
        "capture_payloads": False,
        "eval_sample_rate": 0.0,
    }
    return RoutewayConfig.model_validate(dumped)


@pytest.fixture
def echo_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        if payload.get("stream"):
            delta = f'{{"delta": {{"content": "ok:{model}"}}}}'
            body = f'data: {{"model": "{model}", "choices": [{delta}]}}\n\ndata: [DONE]\n\n'
            return httpx.Response(
                200,
                content=body.encode(),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(200, json=chat_response(f"ok:{model}", model=model))

    return httpx.MockTransport(handler)


@pytest.fixture
def gateway(
    example_config: RoutewayConfig, echo_transport: httpx.MockTransport
) -> Iterator[Routeway]:
    rw = Routeway(example_config, transport=echo_transport)
    yield rw
    rw.close()
