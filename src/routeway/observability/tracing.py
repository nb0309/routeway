"""In-process request traces with optional child spans."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SpanRecord:
    name: str
    latency_ms: float
    status: str = "ok"


@dataclass
class TraceEvent:
    request_id: str
    model_alias: str | None = None
    provider_model: str | None = None
    route_reason: str | None = None
    cache_hit: bool = False
    decider_confidence: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    error: str | None = None
    error_class: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    spans: list[SpanRecord] = field(default_factory=list)
    prompt: str | None = None
    response: str | None = None
    eval_scores: dict[str, float] | None = None
    decider_cost_usd: float | None = None
    decider_input_tokens: int | None = None
    decider_output_tokens: int | None = None
    decider_model: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "model_alias": self.model_alias,
            "provider_model": self.provider_model,
            "route_reason": self.route_reason,
            "cache_hit": self.cache_hit,
            "decider_confidence": self.decider_confidence,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "error_class": self.error_class,
            "tags": self.tags,
            "attempts": self.attempts,
            "spans": [
                {"name": item.name, "latency_ms": item.latency_ms, "status": item.status}
                for item in self.spans
            ],
            "prompt": self.prompt,
            "response": self.response,
            "eval_scores": self.eval_scores,
            "decider_cost_usd": self.decider_cost_usd,
            "decider_input_tokens": self.decider_input_tokens,
            "decider_output_tokens": self.decider_output_tokens,
            "decider_model": self.decider_model,
        }


class TraceSession:
    def __init__(self, request_id: str | None = None) -> None:
        self.request_id = request_id or str(uuid.uuid4())
        self.started = time.perf_counter()
        self.spans: list[SpanRecord] = []

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            self.spans.append(
                SpanRecord(
                    name=name,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    status=status,
                )
            )
