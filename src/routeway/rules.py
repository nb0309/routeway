"""Deterministic fast-path rules that skip the decision model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from routeway.types import Message, ModelSpec, ModelTier


@dataclass(frozen=True)
class FastPath:
    reason: str
    tier: ModelTier | None = None


def has_tools(extra: Mapping[str, object] | None) -> bool:
    if not extra:
        return False
    tools = extra.get("tools")
    if isinstance(tools, Sequence) and not isinstance(tools, (str, bytes)) and len(tools) > 0:
        return True
    choice = extra.get("tool_choice")
    if choice is None:
        return False
    if isinstance(choice, str) and choice.lower() in {"", "none"}:
        return False
    return True


def match_fast_path(
    candidates: Sequence[ModelSpec],
    messages: Sequence[Message],
    extra: Mapping[str, object] | None = None,
) -> FastPath | None:
    del messages
    if has_tools(extra):
        return FastPath(reason="rule:tools", tier=ModelTier.HEAVY)
    if candidates and not any(spec.tier is ModelTier.LIGHT for spec in candidates):
        return FastPath(reason="rule:context", tier=ModelTier.HEAVY)
    return None


def pool_for_tier(candidates: Sequence[ModelSpec], tier: ModelTier | None) -> list[ModelSpec]:
    if tier is None:
        return list(candidates)
    matched = [spec for spec in candidates if spec.tier is tier]
    return matched or list(candidates)
