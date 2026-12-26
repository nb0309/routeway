"""Tracing, redaction, and pluggable sinks."""

from __future__ import annotations

from routeway.observability.redaction import maybe_payload, redact_text
from routeway.observability.sinks import (
    CallbackSink,
    FanoutSink,
    NullSink,
    OtlpSink,
    PostgresSink,
    Sink,
    SqliteSink,
    StdoutSink,
    make_sinks,
    sqlite_sink_of,
)
from routeway.observability.tracing import SpanRecord, TraceEvent, TraceSession

__all__ = [
    "CallbackSink",
    "FanoutSink",
    "NullSink",
    "OtlpSink",
    "PostgresSink",
    "Sink",
    "SpanRecord",
    "SqliteSink",
    "StdoutSink",
    "TraceEvent",
    "TraceSession",
    "make_sinks",
    "sqlite_sink_of",
    "maybe_payload",
    "redact_text",
]
