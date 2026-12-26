"""Input/output guardrail hook protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from routeway.types import Message, ToolCall


@dataclass
class OutputContext:
    response_format: str | None = None
    schema: Any = None
    parsed: Any = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class InputGuardrail(Protocol):
    name: str

    def apply(self, messages: list[Message]) -> list[Message]: ...


class OutputGuardrail(Protocol):
    name: str

    def apply(self, text: str, ctx: OutputContext) -> str: ...
