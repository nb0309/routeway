"""Stable sha256 keys for exact-match cache entries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from routeway.types import Message


def schema_fingerprint(schema: Any) -> str | None:
    if schema is None:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":"))
    if isinstance(schema, Mapping):
        return json.dumps(dict(schema), sort_keys=True, separators=(",", ":"), default=str)
    return str(schema)


def cache_key(
    *,
    tenant: str,
    messages: Sequence[Message],
    request_model: str,
    goal: str,
    response_format: str | None,
    extra: Mapping[str, object] | None,
    schema: Any = None,
    fingerprint: str | None = None,
    allow_fallback: bool | None = None,
    fallback: Sequence[str] | None = None,
) -> str:
    payload = {
        "tenant": tenant,
        "messages": [
            {
                "role": item.role,
                "content": item.content,
                "tool_calls": [call.model_dump() for call in item.tool_calls],
            }
            for item in messages
        ],
        "model": request_model,
        "goal": goal,
        "response_format": response_format,
        "extra": extra or {},
        "schema": schema_fingerprint(schema),
        "fingerprint": fingerprint or "",
        "allow_fallback": allow_fallback,
        "fallback": list(fallback or []),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
