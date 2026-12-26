"""Pick an adapter from `ModelSpec.provider`."""

from __future__ import annotations

import httpx

from routeway.providers.anthropic import AnthropicProvider
from routeway.providers.openai_compat import (
    DEFAULT_API_KEY_ENV,
    OpenAICompatProvider,
    resolve_api_key_env,
)
from routeway.types import ModelSpec


def provider_kind(spec: ModelSpec) -> str:
    if spec.provider == "anthropic":
        return "anthropic"
    return "openai_compat"


def api_key_env_for(spec: ModelSpec) -> str | None:
    return resolve_api_key_env(spec) or DEFAULT_API_KEY_ENV.get(spec.provider)


class ProviderSet:
    def __init__(
        self,
        async_client: httpx.AsyncClient,
        sync_client: httpx.Client,
    ) -> None:
        self.openai_compat = OpenAICompatProvider(async_client, sync_client)
        self.anthropic = AnthropicProvider(async_client, sync_client)

    def for_spec(self, spec: ModelSpec) -> OpenAICompatProvider | AnthropicProvider:
        if provider_kind(spec) == "anthropic":
            return self.anthropic
        return self.openai_compat
