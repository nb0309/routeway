"""Built-in PII redaction, prompt-injection, empty/refusal, and JSON/Pydantic checks."""

from __future__ import annotations

import re
from json import JSONDecodeError
from typing import Any

from pydantic import BaseModel, ValidationError

from routeway.exceptions import GuardrailError, ProviderError
from routeway.guardrails.base import OutputContext
from routeway.jsonutil import loads_jsonish
from routeway.routing import weak_answer_error
from routeway.types import Message

_EMAIL = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"
)
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]+)\b")

_INJECTION = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"developer\s+mode", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
)


def redact_pii(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _SSN.sub("[SSN]", text)
    return _SECRET.sub("[SECRET]", text)


class PiiInputRail:
    name = "pii"

    def apply(self, messages: list[Message]) -> list[Message]:
        return [
            message.model_copy(update={"content": redact_pii(message.content)})
            for message in messages
        ]


class PiiOutputRail:
    name = "pii"

    def apply(self, text: str, ctx: OutputContext) -> str:
        del ctx
        return redact_pii(text)


class PromptInjectionRail:
    name = "prompt_injection"

    def apply(self, messages: list[Message]) -> list[Message]:
        for message in messages:
            if message.role != "user":
                continue
            for pattern in _INJECTION:
                if pattern.search(message.content):
                    raise GuardrailError(
                        "prompt injection detected",
                        rail=self.name,
                        phase="input",
                    )
        return messages


class EmptyOrRefusalRail:
    name = "empty_or_refusal"

    def apply(self, text: str, ctx: OutputContext) -> str:
        if ctx.tool_calls:
            return text
        err = weak_answer_error(text, want_json=False)
        if err is not None:
            raise err
        return text


class JsonSchemaRail:
    name = "json_schema"

    def apply(self, text: str, ctx: OutputContext) -> str:
        if ctx.tool_calls and ctx.schema is None and not _wants_json(ctx.response_format):
            return text
        if ctx.schema is None and not _wants_json(ctx.response_format):
            return text
        try:
            data = loads_jsonish(text)
        except JSONDecodeError as exc:
            raise ProviderError(
                "invalid JSON response", retryable=True, kind="empty_response"
            ) from exc
        schema = ctx.schema
        if schema is None:
            ctx.parsed = data
            return text
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            try:
                obj = schema.model_validate(data)
            except ValidationError as exc:
                raise ProviderError(
                    f"schema validation failed: {exc.error_count()} error(s)",
                    retryable=True,
                    kind="guardrail_fail",
                ) from exc
            ctx.parsed = obj.model_dump()
            return text
        if isinstance(schema, dict):
            _check_json_schema(data, schema)
            ctx.parsed = data
            return text
        ctx.parsed = data
        return text


def _check_json_schema(data: object, schema: dict[str, Any]) -> None:
    required = schema.get("required") or []
    if not isinstance(required, list):
        return
    if not isinstance(data, dict):
        raise ProviderError(
            "schema validation failed: expected object",
            retryable=True,
            kind="guardrail_fail",
        )
    missing = [key for key in required if not isinstance(key, str) or key not in data]
    if missing:
        raise ProviderError(
            f"schema validation failed: missing {missing}",
            retryable=True,
            kind="guardrail_fail",
        )


def _wants_json(response_format: str | None) -> bool:
    if not response_format:
        return False
    return response_format.lower() in {"json", "json_object", "json_schema"}
