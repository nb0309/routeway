"""Routeway — in-process LLM gateway."""

from routeway.client import Routeway
from routeway.exceptions import (
    AllAttemptsFailed,
    BudgetExceeded,
    ConfigError,
    GuardrailError,
    NoCandidateError,
    ProviderError,
    RoutewayError,
    UnknownModelError,
)
from routeway.types import (
    Attempt,
    Message,
    ModelSpec,
    ModelTier,
    Pricing,
    Response,
    RoutewayConfig,
    StreamDelta,
    ToolCall,
    Usage,
)

__all__ = [
    "AllAttemptsFailed",
    "Attempt",
    "BudgetExceeded",
    "ConfigError",
    "GuardrailError",
    "Message",
    "ModelSpec",
    "ModelTier",
    "NoCandidateError",
    "Pricing",
    "ProviderError",
    "Response",
    "Routeway",
    "RoutewayConfig",
    "RoutewayError",
    "StreamDelta",
    "ToolCall",
    "UnknownModelError",
    "Usage",
]

__version__ = "0.1.0"
