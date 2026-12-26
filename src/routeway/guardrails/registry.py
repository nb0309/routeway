"""Ordered execution of input then output guardrails."""

from __future__ import annotations

from routeway.guardrails.base import InputGuardrail, OutputContext, OutputGuardrail
from routeway.types import Message


class GuardrailPipeline:
    def __init__(
        self,
        *,
        inputs: list[InputGuardrail] | None = None,
        outputs: list[OutputGuardrail] | None = None,
    ) -> None:
        self.inputs: list[InputGuardrail] = list(inputs or [])
        self.outputs: list[OutputGuardrail] = list(outputs or [])

    def run_input(self, messages: list[Message]) -> list[Message]:
        current = messages
        for rail in self.inputs:
            current = rail.apply(current)
        return current

    def run_output(self, text: str, ctx: OutputContext) -> str:
        current = text
        for rail in self.outputs:
            current = rail.apply(current, ctx)
        return current
