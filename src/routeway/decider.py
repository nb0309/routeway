"""System One decision-model adapter (Clef-Flash, TypeSafe Jev, or a registry alias)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from routeway.exceptions import UnknownModelError
from routeway.providers.openai_compat import DEFAULT_API_KEY_ENV
from routeway.registry import ModelRegistry
from routeway.types import DeciderConfig, Message, ModelSpec, ModelTier, Usage

DECIDER_SYSTEM = (
    "Classify the user task as light or heavy. "
    "Light: lookup, summary, rewrite, extraction, small talk. "
    "Heavy: reasoning, proofs, code, math, planning, multi-step tools. "
    'Reply with JSON only: {"tier":"light"|"heavy","confidence":0.0-1.0}.'
)

_TIER_ALIASES = {
    "light": ModelTier.LIGHT,
    "easy": ModelTier.LIGHT,
    "simple": ModelTier.LIGHT,
    "heavy": ModelTier.HEAVY,
    "hard": ModelTier.HEAVY,
    "complex": ModelTier.HEAVY,
}

_JSON_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Decision:
    tier: ModelTier | None
    confidence: float | None = None
    raw: str = ""
    usage: Usage | None = None
    cost_usd: float | None = None
    model_alias: str | None = None


def decider_spec(config: DeciderConfig, registry: ModelRegistry) -> ModelSpec | None:
    if not config.model:
        return None
    try:
        return registry.get(config.model)
    except UnknownModelError:
        pass
    timeout = config.timeout_ms
    return ModelSpec(
        alias="_decider",
        target=config.model,
        tier=ModelTier.LIGHT,
        timeout_ms=timeout,
        api_key_env=config.api_key_env or _default_key_env(config.model),
        base_url=config.base_url,
        capabilities=["chat", "json"],
    )


def _default_key_env(target: str) -> str | None:
    provider = target.split("/", 1)[0]
    mapped = {
        **DEFAULT_API_KEY_ENV,
        "typesafe": "TYPESAFE_API_KEY",
        "jev": "TYPESAFE_API_KEY",
    }
    return mapped.get(provider)


def trim_for_decider(messages: list[Message], max_tokens: int) -> list[Message]:
    budget = max(32, max_tokens) * _CHARS_PER_TOKEN
    instruction = next((item for item in reversed(messages) if item.role == "user"), None)
    if instruction is None:
        fallback = messages[-1].content if messages else "Classify this task."
        instruction = Message(role="user", content=fallback)
    if len(instruction.content) <= budget:
        task = instruction.content
    else:
        task = instruction.content[:budget]
    header = len("Context:\n") + len("\n\nTask:\n")
    leftover = max(0, budget - len(task) - header)
    context: list[str] = []
    for item in reversed([m for m in messages if m is not instruction]):
        if leftover <= 0:
            break
        label = f"{item.role}: "
        room = leftover - len(label)
        if room <= 0:
            break
        snippet = item.content if len(item.content) <= room else item.content[-room:]
        context.append(label + snippet)
        leftover -= len(label) + len(snippet)
    context.reverse()
    if context:
        user_content = "Context:\n" + "\n".join(context) + "\n\nTask:\n" + task
    else:
        user_content = task
    return [
        Message(role="system", content=DECIDER_SYSTEM),
        Message(role="user", content=user_content),
    ]


def parse_decision(text: str) -> Decision:
    raw = str(text).strip()
    data = _extract_json(raw)
    if data is not None:
        tier = _parse_tier(data.get("tier") or data.get("difficulty") or data.get("label"))
        confidence = _parse_confidence(data.get("confidence") or data.get("score"))
        return Decision(tier=tier, confidence=confidence, raw=raw)
    lowered = raw.lower()
    if re.search(r"\bheavy\b", lowered):
        return Decision(tier=ModelTier.HEAVY, confidence=None, raw=raw)
    if re.search(r"\blight\b", lowered):
        return Decision(tier=ModelTier.LIGHT, confidence=None, raw=raw)
    return Decision(tier=None, confidence=None, raw=raw)


def apply_confidence_gate(decision: Decision, threshold: float) -> Decision:
    if decision.tier is ModelTier.LIGHT:
        if decision.confidence is None or decision.confidence < threshold:
            return Decision(
                tier=ModelTier.HEAVY,
                confidence=decision.confidence,
                raw=decision.raw,
            )
    return decision


def _extract_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, count=1, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        loaded = json.loads(stripped)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        loaded = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _parse_tier(value: object) -> ModelTier | None:
    if not isinstance(value, str):
        return None
    return _TIER_ALIASES.get(value.strip().lower())


def _parse_confidence(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    if number > 1.0:
        number = number / 100.0
    return max(0.0, min(1.0, number))
