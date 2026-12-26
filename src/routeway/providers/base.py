"""Provider protocol. V1 ships one OpenAI-compatible adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from routeway.types import ChatResult, Message, ModelSpec, StreamDelta


class Provider(Protocol):
    def chat(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> ChatResult: ...

    async def achat(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> ChatResult: ...

    async def astream(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> AsyncIterator[StreamDelta]: ...
