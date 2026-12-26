from __future__ import annotations

from pathlib import Path

import httpx
from helpers import chat_response

from routeway import Routeway
from routeway.evals import run_eval
from routeway.evals.scorers import passed, score_case
from routeway.types import Response, RoutewayConfig, Usage


def test_score_case_json_and_alias() -> None:
    response = Response(
        text='{"ok": true}',
        model_alias="llama-light",
        route_reason="call",
        request_id="r1",
        usage=Usage(input_tokens=1, output_tokens=1),
        cost_usd=0.0001,
    )
    scores = score_case(
        text=response.text,
        response=response,
        expect={
            "not_empty": True,
            "json": True,
            "model_alias": "llama-light",
            "max_cost_usd": 1.0,
        },
    )
    assert passed(scores)


def test_run_eval_dataset(example_config: RoutewayConfig, tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        '{"id": "a", "messages": [{"role": "user", "content": "hi"}],'
        ' "expect": {"not_empty": true}, "call": {"model": "llama-light"}}\n',
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_response("hello there", model="x"))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        results = run_eval(rw, dataset)
        assert len(results) == 1
        assert results[0].ok is True
        assert results[0].case_id == "a"
    finally:
        rw.close()


def test_run_eval_records_failures(example_config: RoutewayConfig) -> None:
    cases = [
        {
            "id": "bad-json",
            "messages": [{"role": "user", "content": "hi"}],
            "expect": {"json": True},
            "call": {"model": "llama-light", "response_format": "json", "allow_fallback": False},
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_response("not-json", model="x"))

    rw = Routeway(example_config, transport=httpx.MockTransport(handler))
    try:
        results = run_eval(rw, cases)
        assert results[0].ok is False
    finally:
        rw.close()
