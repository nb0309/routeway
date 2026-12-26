"""Ordered pre/post guardrail pipeline."""

from __future__ import annotations

from routeway.exceptions import ConfigError
from routeway.guardrails.base import OutputContext
from routeway.guardrails.builtin import (
    EmptyOrRefusalRail,
    JsonSchemaRail,
    PiiInputRail,
    PiiOutputRail,
    PromptInjectionRail,
)
from routeway.guardrails.registry import GuardrailPipeline
from routeway.types import GuardrailsConfig

_INPUT_BUILTINS = {
    "pii": PiiInputRail,
    "prompt_injection": PromptInjectionRail,
}
_OUTPUT_BUILTINS = {
    "pii": PiiOutputRail,
    "empty_or_refusal": EmptyOrRefusalRail,
    "json_schema": JsonSchemaRail,
}


def make_pipeline(
    config: GuardrailsConfig,
    extra: list[object] | None = None,
) -> GuardrailPipeline:
    inputs: list[object] = []
    outputs: list[object] = []
    if config.enabled:
        for name in config.input:
            if name == "pii" and not config.redact_pii:
                continue
            factory = _INPUT_BUILTINS.get(name)
            if factory is None:
                raise ConfigError(f"Unknown input guardrail {name!r}")
            inputs.append(factory())
        for name in config.output:
            if name == "pii" and not config.redact_pii:
                continue
            factory = _OUTPUT_BUILTINS.get(name)
            if factory is None:
                raise ConfigError(f"Unknown output guardrail {name!r}")
            outputs.append(factory())
    for rail in extra or []:
        phase = getattr(rail, "phase", "output")
        if phase == "input":
            inputs.append(rail)
        else:
            outputs.append(rail)
    return GuardrailPipeline(inputs=inputs, outputs=outputs)  # type: ignore[arg-type]


__all__ = ["GuardrailPipeline", "OutputContext", "make_pipeline"]
