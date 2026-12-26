"""Built-in eval scorers plus a custom hook protocol."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Protocol

from routeway.routing import looks_like_refusal
from routeway.types import Response


class Scorer(Protocol):
    name: str

    def score(
        self,
        *,
        text: str,
        response: Response | None,
        expect: Mapping[str, Any],
    ) -> float | None: ...


def score_case(
    *,
    text: str,
    response: Response | None,
    expect: Mapping[str, Any],
    extra: list[Scorer] | None = None,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if expect.get("not_empty") or not expect:
        scores["not_empty"] = 1.0 if str(text).strip() else 0.0
    if expect.get("json") or expect.get("json_valid"):
        scores["json_valid"] = _json_score(text)
    if "not_refusal" in expect:
        scores["not_refusal"] = 0.0 if looks_like_refusal(text) else 1.0
    if "contains" in expect:
        needle = str(expect["contains"])
        scores["contains"] = 1.0 if needle in text else 0.0
    if "model_alias" in expect and response is not None:
        scores["model_alias"] = 1.0 if response.model_alias == expect["model_alias"] else 0.0
    if "max_cost_usd" in expect and response is not None:
        cap = float(expect["max_cost_usd"])
        cost = response.cost_usd
        scores["max_cost_usd"] = 1.0 if cost is None or cost <= cap else 0.0
    for scorer in extra or []:
        value = scorer.score(text=text, response=response, expect=expect)
        if value is not None:
            scores[scorer.name] = value
    return scores


def online_scores(text: str, response: Response | None = None) -> dict[str, float]:
    del response
    return {
        "not_empty": 1.0 if str(text).strip() else 0.0,
        "not_refusal": 0.0 if looks_like_refusal(text) else 1.0,
        "json_valid": _json_score(text) if text.lstrip().startswith(("{", "[")) else 1.0,
    }


def passed(scores: Mapping[str, float]) -> bool:
    return all(value >= 1.0 for value in scores.values())


def _json_score(text: str) -> float:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return 0.0
    return 1.0
