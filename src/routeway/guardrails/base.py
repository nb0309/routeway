"""Input/output guardrail hook protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from routeway.types import Message


@dataclass
class OutputContext:
    response_format: str | None = None
    schema: Any = None
    parsed: Any = None


class InputGuardrail(Protocol):
    name: str

    def apply(self, messages: list[Message]) -> list[Message]: ...


class OutputGuardrail(Protocol):
    name: str

    def apply(self, text: str, ctx: OutputContext) -> str: ...
