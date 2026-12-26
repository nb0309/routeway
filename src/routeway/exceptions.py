"""Public error types. Callers should catch these, not pydantic or httpx errors."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from routeway.types import Attempt


class RoutewayError(Exception):
    """Base class for every Routeway error."""


class ConfigError(RoutewayError):
    """YAML is missing, unreadable, or fails schema validation."""


class UnknownModelError(RoutewayError):
    """An alias is not in the registry."""


class NoCandidateError(RoutewayError):
    """Auto-routing filtered out every enabled model."""

    def __init__(self, message: str, rejections: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.rejections = rejections or {}


class ProviderError(RoutewayError):
    """A single provider attempt failed. Retryable errors continue the fallback chain."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
        retry_after_s: float | None = None,
        kind: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.kind = kind


class AllAttemptsFailed(RoutewayError):
    """Every candidate in the attempt chain failed."""

    def __init__(self, message: str, attempts: list[Attempt]) -> None:
        super().__init__(message)
        self.attempts = attempts


class BudgetExceeded(RoutewayError):
    """Cumulative spend reached the configured hard cap."""

    def __init__(self, message: str, *, total_usd: float, hard_cap_usd: float) -> None:
        super().__init__(message)
        self.total_usd = total_usd
        self.hard_cap_usd = hard_cap_usd


class GuardrailError(RoutewayError):
    """An input guardrail blocked the request before any provider call."""

    def __init__(self, message: str, *, rail: str, phase: str = "input") -> None:
        super().__init__(message)
        self.rail = rail
        self.phase = phase
