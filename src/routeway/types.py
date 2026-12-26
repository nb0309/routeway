"""Request, response, and config shapes. Unused YAML blocks are stored for later steps."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Goal = Literal["cheapest", "fastest", "best"]
LoadBalancingStrategy = Literal["weighted_round_robin", "least_latency", "least_in_flight"]
LB_STRATEGIES: tuple[str, ...] = (
    "weighted_round_robin",
    "least_latency",
    "least_in_flight",
)


class ModelTier(str, Enum):
    LIGHT = "light"
    HEAVY = "heavy"


class Pricing(BaseModel):
    """USD per million tokens. Missing rates mean cost cannot be computed for that side."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: float | None = None
    output_per_mtok: float | None = None

    def estimate(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        cost = 0.0
        priced = False
        if input_tokens is not None and self.input_per_mtok is not None:
            cost += input_tokens * self.input_per_mtok / 1_000_000
            priced = True
        if output_tokens is not None and self.output_per_mtok is not None:
            cost += output_tokens * self.output_per_mtok / 1_000_000
            priced = True
        return cost if priced else None


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alias: str = ""
    target: str
    tier: ModelTier = ModelTier.LIGHT
    weight: float = 1.0
    fallback_to: list[str] = Field(default_factory=list)
    enabled: bool = True
    context_window: int | None = None
    timeout_ms: int | None = None
    api_key_env: str | list[str] | None = None
    base_url: str | None = None
    pricing: Pricing | None = None
    capabilities: list[str] = Field(default_factory=lambda: ["chat"])

    @field_validator("api_key_env", mode="before")
    @classmethod
    def _normalize_api_key_env(cls, value: object) -> str | list[str] | None:
        if value == "" or value == []:
            return None
        return value  # type: ignore[return-value]

    def key_envs(self) -> list[str]:
        raw = self.api_key_env
        if raw is None:
            return []
        if isinstance(raw, str):
            return [raw]
        return [name for name in raw if name]

    @property
    def provider(self) -> str:
        return self.target.split("/", 1)[0]

    @property
    def model_id(self) -> str:
        _, _, rest = self.target.partition("/")
        return rest if rest else self.target


class DeciderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    confidence_threshold: float = 0.75
    max_input_tokens: int = 300
    timeout_ms: int = 8000
    base_url: str | None = None
    api_key_env: str | None = None


class LoadBalancingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: LoadBalancingStrategy = "weighted_round_robin"
    respect_rate_limits: bool = True


class CircuitBreakerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = 5
    cooldown_seconds: int = 60


class FallbackConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_retries: int = 2
    retry_on: list[str] = Field(
        default_factory=lambda: [
            "timeout",
            "rate_limit",
            "server_error",
            "empty_response",
            "guardrail_fail",
        ]
    )
    escalate_weak_light_to_heavy: bool = True
    allow_fallback_when_pinned: bool = True
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


CacheBackend = Literal["memory", "redis"]
BudgetState = Literal["ok", "soft_exceeded"]


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    backend: CacheBackend = "memory"
    max_entries: int = 1024
    ttl_seconds: int = 3600
    redis_url_env: str = "REDIS_URL"
    key_prefix: str = "routeway"


class BudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hard_cap_usd: float | None = None
    soft_cap_usd: float | None = None


class GuardrailsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    input: list[str] = Field(default_factory=lambda: ["prompt_injection", "pii"])
    output: list[str] = Field(
        default_factory=lambda: ["empty_or_refusal", "json_schema", "pii"]
    )
    redact_pii: bool = True


class SqliteSinkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = ".routeway/traces.db"
    retention_days: int = 30


class ObservabilityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sinks: list[str] = Field(default_factory=list)
    capture_payloads: bool = False
    sqlite: SqliteSinkConfig = Field(default_factory=SqliteSinkConfig)
    otlp_endpoint: str | None = None
    postgres_dsn_env: str = "ROUTEWAY_POSTGRES_DSN"
    eval_sample_rate: float = 0.0


class RoutewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_model: str = "auto"
    default_goal: Goal = "cheapest"
    decider: DeciderConfig = Field(default_factory=DeciderConfig)
    load_balancing: LoadBalancingConfig = Field(default_factory=LoadBalancingConfig)
    fallback: FallbackConfig = Field(default_factory=FallbackConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    models: dict[str, ModelSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _bind_aliases_and_validate(self) -> RoutewayConfig:
        bound: dict[str, ModelSpec] = {}
        for alias, spec in self.models.items():
            bound[alias] = spec.model_copy(update={"alias": alias}) if spec.alias != alias else spec
        self.models = bound

        known = set(self.models)
        for alias, spec in self.models.items():
            unknown = [name for name in spec.fallback_to if name not in known]
            if unknown:
                raise ValueError(f"Model {alias!r} fallback_to has unknown aliases: {unknown}")

        if self.default_model != "auto" and self.default_model not in self.models:
            raise ValueError(f"default_model {self.default_model!r} is not a registered alias")
        return self


class ToolCall(BaseModel):
    id: str = ""
    name: str
    arguments: str = "{}"


class Message(BaseModel):
    role: str
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class Attempt(BaseModel):
    model_alias: str
    provider_model: str | None = None
    success: bool
    error: str | None = None
    status_code: int | None = None
    latency_ms: float | None = None
    usage: Usage | None = None
    cost_usd: float | None = None
    api_key_env: str | None = None


class Response(BaseModel):
    text: str
    model_alias: str
    provider_model: str | None = None
    route_reason: str
    request_id: str
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float | None = None
    latency_ms: float | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    cache_hit: bool = False
    budget_state: BudgetState = "ok"
    parsed: Any = None
    decider_confidence: float | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class StreamDelta(BaseModel):
    text: str = ""
    model_alias: str | None = None
    provider_model: str | None = None
    request_id: str | None = None
    usage: Usage | None = None
    cost_usd: float | None = None
    done: bool = False
    route_reason: str | None = None
    attempts: list[Attempt] | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ChatResult(BaseModel):
    text: str
    provider_model: str | None = None
    usage: Usage = Field(default_factory=Usage)
    raw: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)


def as_messages(messages: Sequence[Message | Mapping[str, Any]]) -> list[Message]:
    out: list[Message] = []
    for item in messages:
        if isinstance(item, Message):
            out.append(item)
            continue
        calls = item.get("tool_calls") or []
        parsed_calls = [
            call if isinstance(call, ToolCall) else ToolCall.model_validate(_coerce_tool_call(call))
            for call in calls
        ]
        out.append(
            Message(
                role=str(item.get("role") or "user"),
                content=str(item.get("content") or ""),
                name=str(item["name"]) if item.get("name") else None,
                tool_call_id=str(item["tool_call_id"]) if item.get("tool_call_id") else None,
                tool_calls=parsed_calls,
            )
        )
    return out


def _coerce_tool_call(call: object) -> dict[str, Any]:
    if isinstance(call, Mapping):
        function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
        name = call.get("name") or (function.get("name") if isinstance(function, Mapping) else "")
        arguments = call.get("arguments")
        if arguments is None and isinstance(function, Mapping):
            arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {})
        return {
            "id": str(call.get("id") or ""),
            "name": str(name or ""),
            "arguments": arguments,
        }
    return {"id": "", "name": str(call), "arguments": "{}"}
