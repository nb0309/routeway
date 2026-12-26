"""Offline JSONL replay against the current Routeway config."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from routeway.evals.scorers import Scorer, passed, score_case
from routeway.types import Response


class EvalCaseResult:
    def __init__(
        self,
        case_id: str,
        scores: dict[str, float],
        ok: bool,
        error: str | None = None,
        request_id: str | None = None,
    ) -> None:
        self.case_id = case_id
        self.scores = scores
        self.ok = ok
        self.error = error
        self.request_id = request_id


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text or text.startswith("#"):
                continue
            item = json.loads(text)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(item)
    return rows


def run_eval(
    gateway: Any,
    dataset: str | Path | Sequence[dict[str, Any]],
    *,
    extra_scorers: list[Scorer] | None = None,
) -> list[EvalCaseResult]:
    cases = list(dataset) if not isinstance(dataset, (str, Path)) else load_jsonl(dataset)
    results: list[EvalCaseResult] = []
    for index, case in enumerate(cases):
        case_id = str(case.get("id") or index)
        messages = case.get("messages") or [{"role": "user", "content": case.get("prompt", "")}]
        expect = case.get("expect") or {}
        kwargs = dict(case.get("call") or {})
        try:
            response: Response = gateway.complete(messages=messages, **kwargs)
            scores = score_case(
                text=response.text,
                response=response,
                expect=expect,
                extra=extra_scorers,
            )
            results.append(
                EvalCaseResult(
                    case_id,
                    scores,
                    passed(scores),
                    request_id=response.request_id,
                )
            )
        except Exception as exc:  # noqa: BLE001 — eval harness records any failure
            results.append(EvalCaseResult(case_id, {}, False, error=str(exc)))
    return results
