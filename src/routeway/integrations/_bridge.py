"""Shared conversion helpers for optional framework adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from routeway.types import Goal, Message, as_messages


def pin_or_auto(model: str | None) -> str | None:
    if model is None or model == "auto":
        return None
    return model


def call_options(extra_body: Mapping[str, Any] | None) -> dict[str, Any]:
    body = dict(extra_body or {})
    options: dict[str, Any] = {}
    for key in ("goal", "max_cost_usd", "tags", "allow_fallback", "fallback", "schema"):
        if key in body:
            options[key] = body.pop(key)
    leftover = {key: value for key, value in body.items() if value is not None}
    if leftover:
        options["extra"] = leftover
    return options


def as_user_messages(content: str | Sequence[Any]) -> list[Message]:
    if isinstance(content, str):
        return [Message(role="user", content=content)]
    return as_messages(list(_normalize_message(item) for item in content))


def _normalize_message(item: Any) -> Message | dict[str, str]:
    if isinstance(item, Message):
        return item
    if isinstance(item, Mapping):
        role = str(item.get("role") or item.get("type") or "user")
        if role in {"human", "user"}:
            role = "user"
        elif role in {"ai", "assistant"}:
            role = "assistant"
        elif role == "system":
            role = "system"
        content = item.get("content") or item.get("text") or ""
        return {"role": role, "content": str(content)}
    role = str(getattr(item, "type", None) or getattr(item, "role", "user"))
    if role in {"human", "user"}:
        role = "user"
    elif role in {"ai", "assistant"}:
        role = "assistant"
    content = getattr(item, "content", None) or getattr(item, "text", "")
    if not isinstance(content, str):
        content = str(content)
    return {"role": role, "content": content}


def require_extra(module: str, extra: str) -> None:
    try:
        __import__(module)
    except ImportError as exc:
        raise ImportError(
            f"routeway.{extra} extra is required (pip install routeway[{extra}])"
        ) from exc


def goal_or_default(value: object) -> Goal | None:
    if value is None:
        return None
    text = str(value)
    if text in {"cheapest", "fastest", "best"}:
        return text  # type: ignore[return-value]
    return None
