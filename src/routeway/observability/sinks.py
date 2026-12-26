"""Pluggable trace sinks: SQLite, stdout JSON, callback, OTLP, Postgres."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, TextIO

from routeway.exceptions import ConfigError
from routeway.observability.tracing import TraceEvent
from routeway.types import ObservabilityConfig

_CREATE_TRACES = """
CREATE TABLE IF NOT EXISTS traces (
    request_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    model_alias TEXT,
    route_reason TEXT,
    cache_hit INTEGER,
    decider_confidence REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    latency_ms REAL,
    error TEXT,
    error_class TEXT,
    tags_json TEXT,
    attempts_json TEXT,
    spans_json TEXT,
    prompt TEXT,
    response TEXT,
    eval_scores_json TEXT
)
"""


class Sink(Protocol):
    def emit(self, event: TraceEvent) -> None: ...

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None: ...

    def close(self) -> None: ...


class CallbackSink:
    def __init__(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._callback = callback

    def emit(self, event: TraceEvent) -> None:
        self._callback(event.as_dict())

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        self._callback({"request_id": request_id, "eval_scores": scores})

    def close(self) -> None:
        return None


class StdoutSink:
    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream or sys.stdout

    def emit(self, event: TraceEvent) -> None:
        self._stream.write(json.dumps(event.as_dict(), default=str) + "\n")
        self._stream.flush()

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        payload = {"request_id": request_id, "eval_scores": scores}
        self._stream.write(json.dumps(payload) + "\n")
        self._stream.flush()

    def close(self) -> None:
        return None


class SqliteSink:
    def __init__(self, path: str | Path, *, retention_days: int = 30) -> None:
        self._path = Path(path)
        self._retention_days = retention_days
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_TRACES)
        self._conn.commit()
        self._prune()

    def emit(self, event: TraceEvent) -> None:
        payload = event.as_dict()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    request_id, created_at, model_alias, route_reason, cache_hit,
                    decider_confidence, input_tokens, output_tokens, cost_usd,
                    latency_ms, error, error_class, tags_json, attempts_json,
                    spans_json, prompt, response, eval_scores_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    event.request_id,
                    time.time(),
                    event.model_alias,
                    event.route_reason,
                    int(event.cache_hit),
                    event.decider_confidence,
                    event.input_tokens,
                    event.output_tokens,
                    event.cost_usd,
                    event.latency_ms,
                    event.error,
                    event.error_class,
                    json.dumps(payload["tags"]),
                    json.dumps(payload["attempts"]),
                    json.dumps(payload["spans"]),
                    event.prompt,
                    event.response,
                    json.dumps(event.eval_scores) if event.eval_scores else None,
                ),
            )
            self._conn.commit()

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE traces SET eval_scores_json = ? WHERE request_id = ?",
                (json.dumps(scores), request_id),
            )
            self._conn.commit()

    def query_usage(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0), COUNT(*), model_alias
                FROM traces GROUP BY model_alias
                """
            ).fetchall()
            total = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0), COUNT(*) FROM traces"
            ).fetchone()
        by_model = {
            str(alias): {"cost_usd": float(cost or 0), "count": int(count)}
            for cost, count, alias in rows
            if alias
        }
        return {
            "total_usd": float(total[0] if total else 0),
            "count": int(total[1] if total else 0),
            "by_model": by_model,
        }

    def fetch(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT eval_scores_json, model_alias FROM traces WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        scores = json.loads(row[0]) if row[0] else None
        return {"eval_scores": scores, "model_alias": row[1]}

    def _prune(self) -> None:
        cutoff = time.time() - self._retention_days * 86400
        with self._lock:
            self._conn.execute("DELETE FROM traces WHERE created_at < ?", (cutoff,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class OtlpSink:
    def __init__(self, endpoint: str | None = None, *, exporter: object | None = None) -> None:
        try:
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        except ImportError as exc:
            raise ConfigError(
                "observability sink 'otlp' requires routeway[otel]"
            ) from exc
        self._provider = TracerProvider()
        if exporter is not None:
            self._provider.add_span_processor(SimpleSpanProcessor(exporter))  # type: ignore[arg-type, unused-ignore]
        elif endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
            except ImportError as exc:
                raise ConfigError(
                    "OTLP export needs opentelemetry-exporter-otlp-proto-http "
                    "or pass an exporter"
                ) from exc
            self._provider.add_span_processor(
                SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
            )
        self._tracer = self._provider.get_tracer("routeway")

    def emit(self, event: TraceEvent) -> None:
        with self._tracer.start_as_current_span("routeway.request") as span:
            span.set_attribute("request_id", event.request_id)
            if event.model_alias:
                span.set_attribute("model_alias", event.model_alias)
            if event.route_reason:
                span.set_attribute("route_reason", event.route_reason)
            span.set_attribute("cache_hit", event.cache_hit)
            if event.cost_usd is not None:
                span.set_attribute("estimated_cost_usd", event.cost_usd)
            if event.decider_confidence is not None:
                span.set_attribute("decider_confidence", event.decider_confidence)
            if event.error_class:
                span.set_attribute("error_class", event.error_class)
            for child in event.spans:
                with self._tracer.start_as_current_span(child.name) as nested:
                    nested.set_attribute("latency_ms", child.latency_ms)
                    nested.set_attribute("status", child.status)

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        with self._tracer.start_as_current_span("routeway.eval") as span:
            span.set_attribute("request_id", request_id)
            for name, value in scores.items():
                span.set_attribute(f"eval.{name}", value)

    def close(self) -> None:
        self._provider.shutdown()


class PostgresSink:
    def __init__(self, dsn: str, *, connection: object | None = None) -> None:
        self._own = connection is None
        self._conn: Any
        if connection is not None:
            self._conn = connection
        else:
            try:
                import psycopg
            except ImportError as exc:
                raise ConfigError(
                    "observability sink 'postgres' requires routeway[postgres]"
                ) from exc
            self._conn = psycopg.connect(dsn)
        execute = getattr(self._conn, "execute", None)
        if callable(execute):
            execute(_CREATE_TRACES)
            commit = getattr(self._conn, "commit", None)
            if callable(commit):
                commit()

    def emit(self, event: TraceEvent) -> None:
        payload = event.as_dict()
        execute = self._conn.execute
        execute(
            """
            INSERT INTO traces (
                request_id, created_at, model_alias, route_reason, cache_hit,
                decider_confidence, input_tokens, output_tokens, cost_usd,
                latency_ms, error, error_class, tags_json, attempts_json,
                spans_json, prompt, response, eval_scores_json
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (request_id) DO UPDATE SET
                model_alias = EXCLUDED.model_alias,
                eval_scores_json = EXCLUDED.eval_scores_json
            """,
            (
                event.request_id,
                time.time(),
                event.model_alias,
                event.route_reason,
                int(event.cache_hit),
                event.decider_confidence,
                event.input_tokens,
                event.output_tokens,
                event.cost_usd,
                event.latency_ms,
                event.error,
                event.error_class,
                json.dumps(payload["tags"]),
                json.dumps(payload["attempts"]),
                json.dumps(payload["spans"]),
                event.prompt,
                event.response,
                json.dumps(event.eval_scores) if event.eval_scores else None,
            ),
        )
        commit = getattr(self._conn, "commit", None)
        if callable(commit):
            commit()

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        execute = self._conn.execute
        execute(
            "UPDATE traces SET eval_scores_json = %s WHERE request_id = %s",
            (json.dumps(scores), request_id),
        )
        commit = getattr(self._conn, "commit", None)
        if callable(commit):
            commit()

    def close(self) -> None:
        if self._own:
            closer = getattr(self._conn, "close", None)
            if callable(closer):
                closer()


class FanoutSink:
    def __init__(self, sinks: Sequence[Sink]) -> None:
        self._sinks = list(sinks)

    def emit(self, event: TraceEvent) -> None:
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:
                continue

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        for sink in self._sinks:
            try:
                sink.update_eval(request_id, scores)
            except Exception:
                continue

    def close(self) -> None:
        for sink in self._sinks:
            try:
                sink.close()
            except Exception:
                continue


class NullSink:
    def emit(self, event: TraceEvent) -> None:
        del event

    def update_eval(self, request_id: str, scores: dict[str, float]) -> None:
        del request_id, scores

    def close(self) -> None:
        return None


def sqlite_sink_of(sink: Sink) -> SqliteSink | None:
    if isinstance(sink, SqliteSink):
        return sink
    if isinstance(sink, FanoutSink):
        for child in sink._sinks:
            found = sqlite_sink_of(child)
            if found is not None:
                return found
    return None


def make_sinks(
    config: ObservabilityConfig,
    *,
    on_trace: Callable[[dict[str, Any]], None] | None = None,
    sqlite_path: str | Path | None = None,
    otlp_exporter: object | None = None,
    postgres_connection: object | None = None,
    stdout: TextIO | None = None,
) -> Sink:
    built: list[Sink] = []
    names = list(config.sinks)
    if on_trace is not None and "callback" not in names:
        built.append(CallbackSink(on_trace))
    for name in names:
        if name == "sqlite":
            path = sqlite_path or config.sqlite.path
            built.append(SqliteSink(path, retention_days=config.sqlite.retention_days))
        elif name == "stdout":
            built.append(StdoutSink(stdout))
        elif name == "otlp":
            built.append(OtlpSink(config.otlp_endpoint, exporter=otlp_exporter))
        elif name == "postgres":
            if postgres_connection is not None:
                built.append(PostgresSink("", connection=postgres_connection))
            else:
                dsn = os.environ.get(config.postgres_dsn_env)
                if not dsn:
                    raise ConfigError(
                        f"observability sink 'postgres' needs env {config.postgres_dsn_env}"
                    )
                built.append(PostgresSink(dsn))
        elif name == "callback":
            if on_trace is None:
                raise ConfigError("sink 'callback' requires on_trace=")
            built.append(CallbackSink(on_trace))
        else:
            raise ConfigError(f"Unknown observability sink {name!r}")
    if not built:
        return NullSink()
    if len(built) == 1:
        return built[0]
    return FanoutSink(built)
