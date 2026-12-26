"""Pin precedence and the day-1 heuristic auto scorer."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import NamedTuple

from routeway.decider import Decision
from routeway.exceptions import NoCandidateError, ProviderError, UnknownModelError
from routeway.jsonutil import loads_jsonish
from routeway.registry import ModelRegistry
from routeway.types import FallbackConfig, Goal, Message, ModelSpec, ModelTier

PIN: ContextVar[str | None] = ContextVar("routeway_pin", default=None)
ENV_MODEL = "ROUTEWAY_MODEL"


class RoutePlan(NamedTuple):
    spec: ModelSpec
    reason: str
    chain: list[ModelSpec]
    confidence: float | None = None
    decider: Decision | None = None

# ~4 chars per token is good enough to gate context_window before a real tokenizer exists.
_CHARS_PER_TOKEN = 4


@contextmanager
def pin_alias(alias: str) -> Iterator[str]:
    token: Token[str | None] = PIN.set(alias)
    try:
        yield alias
    finally:
        PIN.reset(token)


def resolve_override(call_model: str | None, instance_default: str) -> tuple[str, str]:
    """Return `(alias_or_auto, route_reason)` using the documented precedence."""
    if call_model:
        return call_model, "call"
    pinned = PIN.get()
    if pinned:
        return pinned, "pinned"
    env = os.environ.get(ENV_MODEL)
    if env:
        return env, "env"
    if instance_default == "auto":
        return "auto", "auto"
    return instance_default, "default"


def estimate_prompt_tokens(messages: list[Message]) -> int:
    total_chars = 0
    for message in messages:
        total_chars += len(message.content)
        for call in message.tool_calls:
            total_chars += len(call.name) + len(call.arguments)
    return max(1, total_chars // _CHARS_PER_TOKEN)


def auto_candidates(
    registry: ModelRegistry,
    *,
    goal: Goal,
    messages: list[Message],
    max_cost_usd: float | None = None,
    require_json: bool = False,
    require_tools: bool = False,
) -> tuple[list[ModelSpec], dict[str, str]]:
    rejections: dict[str, str] = {}
    candidates: list[ModelSpec] = []
    prompt_tokens = estimate_prompt_tokens(messages)

    for spec in registry.list_all():
        if not spec.enabled:
            rejections[spec.alias] = "disabled"
            continue
        caps = set(spec.capabilities)
        if require_json and "json" not in caps:
            rejections[spec.alias] = "missing capability: json"
            continue
        if require_tools and "tools" not in caps:
            rejections[spec.alias] = "missing capability: tools"
            continue
        if spec.context_window is not None and spec.context_window < prompt_tokens:
            rejections[spec.alias] = (
                f"context_window {spec.context_window} < ~{prompt_tokens} prompt tokens"
            )
            continue
        if max_cost_usd is not None and spec.pricing is not None:
            estimate = spec.pricing.estimate(prompt_tokens, prompt_tokens)
            if estimate is not None and estimate > max_cost_usd:
                rejections[spec.alias] = (
                    f"estimated cost {estimate:.6f} exceeds max_cost_usd {max_cost_usd}"
                )
                continue
        candidates.append(spec)

    if not candidates:
        raise NoCandidateError(
            "No enabled model matched auto-routing filters",
            rejections=rejections,
        )
    return candidates, rejections


def same_tier_pool(candidates: list[ModelSpec], winner: ModelSpec) -> list[ModelSpec]:
    return [spec for spec in candidates if spec.tier is winner.tier]


def select_auto(
    registry: ModelRegistry,
    *,
    goal: Goal,
    messages: list[Message],
    max_cost_usd: float | None = None,
    require_json: bool = False,
    require_tools: bool = False,
) -> tuple[ModelSpec, str, dict[str, str]]:
    candidates, rejections = auto_candidates(
        registry,
        goal=goal,
        messages=messages,
        max_cost_usd=max_cost_usd,
        require_json=require_json,
        require_tools=require_tools,
    )
    chosen = pick_goal_winner(candidates, goal)
    return chosen, f"auto:{goal}", rejections


def pick_goal_winner(candidates: list[ModelSpec], goal: Goal) -> ModelSpec:
    return min(candidates, key=lambda spec: _score(spec, goal))


def _score(spec: ModelSpec, goal: Goal) -> tuple[float, float, float]:
    if goal == "cheapest":
        price = (
            spec.pricing.output_per_mtok
            if spec.pricing is not None and spec.pricing.output_per_mtok is not None
            else float("inf")
        )
        tier_rank = 0.0 if spec.tier is ModelTier.LIGHT else 1.0
        return (price, tier_rank, -spec.weight)
    if goal == "fastest":
        tier_rank = 0.0 if spec.tier is ModelTier.LIGHT else 1.0
        return (-spec.weight, tier_rank, 0.0)
    # best: prefer heavy, then higher weight
    tier_rank = 0.0 if spec.tier is ModelTier.HEAVY else 1.0
    return (tier_rank, -spec.weight, 0.0)


def ensure_known(
    registry: ModelRegistry, alias: str, *, require_enabled: bool = True
) -> ModelSpec:
    if alias == "auto":
        raise UnknownModelError("'auto' is not a concrete model alias")
    spec = registry.get(alias)
    if require_enabled and not spec.enabled:
        raise UnknownModelError(f"Model alias {alias!r} is disabled")
    return spec


_REFUSAL_MARKERS = (
    "i'm sorry, i can't",
    "i cannot assist",
    "i can't assist",
    "i'm not able to",
    "as an ai language model",
)


def build_fallback_chain(
    registry: ModelRegistry,
    primary: ModelSpec,
    *,
    per_call: list[str] | None = None,
    allow: bool = True,
    max_retries: int = 2,
    escalate_weak_light_to_heavy: bool = True,
) -> list[ModelSpec]:
    """Ordered unique chain: primary, per-call, YAML fallback_to, same-tier, then heavy."""
    if not allow or max_retries <= 0:
        return [primary]

    seen = {primary.alias}
    extra: list[ModelSpec] = []
    heavies: list[ModelSpec] = []

    def add(alias: str, *, bucket: list[ModelSpec]) -> None:
        if alias in seen:
            return
        try:
            spec = registry.get(alias)
        except UnknownModelError:
            return
        if not spec.enabled:
            return
        seen.add(alias)
        bucket.append(spec)

    for alias in per_call or []:
        add(alias, bucket=extra)
    for alias in registry.resolve_fallback_chain(primary.alias):
        add(alias, bucket=extra)
    for spec in registry.list_all():
        if spec.tier is primary.tier:
            add(spec.alias, bucket=extra)
    if primary.tier is ModelTier.LIGHT and escalate_weak_light_to_heavy:
        ranked = [spec for spec in registry.list_all() if spec.tier is ModelTier.HEAVY]
        ranked.sort(key=lambda spec: (-spec.weight, spec.alias))
        for spec in ranked:
            add(spec.alias, bucket=heavies)

    reserve = 1 if heavies else 0
    room = max(0, max_retries - reserve)
    picked = extra[:room]
    if reserve:
        for spec in heavies:
            if spec.alias not in {item.alias for item in picked}:
                picked.append(spec)
                break
    return [primary, *picked[:max_retries]]


def retry_trigger(exc: ProviderError) -> str | None:
    if exc.kind:
        return exc.kind
    if exc.status_code == 429:
        return "rate_limit"
    if exc.status_code is not None and exc.status_code >= 500:
        return "server_error"
    message = str(exc).lower()
    if message == "timeout" or message.startswith("timeout") or message.startswith("connect error"):
        return "timeout"
    if "empty content" in message or "invalid json" in message:
        return "empty_response"
    return None


def should_continue_chain(exc: ProviderError, retry_on: list[str]) -> bool:
    if not exc.retryable:
        return False
    trigger = retry_trigger(exc)
    if trigger is None:
        return False
    return trigger in retry_on


def counts_toward_circuit(exc: ProviderError) -> bool:
    return retry_trigger(exc) in {"timeout", "server_error", "empty_response"}


def looks_like_refusal(text: str) -> bool:
    lowered = text.strip().lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def weak_answer_error(text: str, *, want_json: bool) -> ProviderError | None:
    if not str(text).strip():
        return ProviderError("empty content", retryable=True, kind="empty_response")
    if looks_like_refusal(text):
        return ProviderError("empty content", retryable=True, kind="empty_response")
    if want_json:
        try:
            loads_jsonish(text)
        except json.JSONDecodeError:
            return ProviderError("invalid JSON response", retryable=True, kind="empty_response")
    return None


def fallback_allowed(
    cfg: FallbackConfig,
    *,
    pinned: bool,
    allow_fallback: bool | None,
) -> bool:
    if allow_fallback is not None:
        return allow_fallback
    if not cfg.enabled:
        return False
    if pinned:
        return cfg.allow_fallback_when_pinned
    return True
