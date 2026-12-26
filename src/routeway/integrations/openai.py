"""Duck-typed OpenAI Chat Completions client that routes through Routeway.

The ``[openai]`` extra is optional: this wrapper does not import the OpenAI SDK.
CrewAI, AutoGen, and similar tools that call ``chat.completions.create`` can
point at ``RoutewayOpenAI`` instead of ``openai.OpenAI``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from routeway.client import Routeway
from routeway.integrations._bridge import as_user_messages, call_options, pin_or_auto
from routeway.types import Response, StreamDelta


@dataclass
class ChoiceMessage:
    role: str
    content: str | None
    tool_calls: list[dict[str, Any]] | None = None


@dataclass
class ChoiceDelta:
    role: str | None = None
    content: str | None = None


@dataclass
class Choice:
    index: int
    message: ChoiceMessage
    finish_reason: str | None = "stop"
    delta: ChoiceDelta = field(default_factory=ChoiceDelta)


@dataclass
class CompletionUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class ChatCompletion:
    id: str
    model: str
    choices: list[Choice]
    usage: CompletionUsage
    object: str = "chat.completion"
    route_reason: str | None = None
    cost_usd: float | None = None
    request_id: str | None = None


@dataclass
class ChatCompletionChunk:
    id: str
    model: str
    choices: list[Choice]
    object: str = "chat.completion.chunk"
    usage: CompletionUsage | None = None
    route_reason: str | None = None
    request_id: str | None = None


class RoutewayOpenAI:
    """Synchronous OpenAI-shaped client mapping ``create`` onto ``Routeway.complete``."""

    def __init__(self, gateway: Routeway) -> None:
        self.gateway = gateway
        self.chat = _Chat(gateway)


class RoutewayAsyncOpenAI:
    """Async OpenAI-shaped client. ``chat.completions.create`` maps to ``Routeway.acomplete``."""

    def __init__(self, gateway: Routeway) -> None:
        self.gateway = gateway
        self.chat = _AsyncChat(gateway)


class _Chat:
    def __init__(self, gateway: Routeway) -> None:
        self.completions = Completions(gateway)


class _AsyncChat:
    def __init__(self, gateway: Routeway) -> None:
        self.completions = AsyncCompletions(gateway)


class Completions:
    def __init__(self, gateway: Routeway) -> None:
        self._gateway = gateway

    def create(
        self,
        *,
        model: str,
        messages: Sequence[Any],
        stream: bool = False,
        extra_body: Mapping[str, Any] | None = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> ChatCompletion | Iterator[ChatCompletionChunk]:
        parsed, options = _prepare(messages, extra_body, response_format, kwargs)
        pin = pin_or_auto(model)
        if stream:
            return _sync_stream(self._gateway, parsed, pin, options)
        result = self._gateway.complete(messages=parsed, model=pin, **options)
        return to_chat_completion(result)

    async def acreate(
        self,
        *,
        model: str,
        messages: Sequence[Any],
        stream: bool = False,
        extra_body: Mapping[str, Any] | None = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        parsed, options = _prepare(messages, extra_body, response_format, kwargs)
        pin = pin_or_auto(model)
        if stream:
            return _async_stream(self._gateway, parsed, pin, options)
        result = await self._gateway.acomplete(messages=parsed, model=pin, **options)
        return to_chat_completion(result)


class AsyncCompletions:
    def __init__(self, gateway: Routeway) -> None:
        self._gateway = gateway

    async def create(
        self,
        *,
        model: str,
        messages: Sequence[Any],
        stream: bool = False,
        extra_body: Mapping[str, Any] | None = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        parsed, options = _prepare(messages, extra_body, response_format, kwargs)
        pin = pin_or_auto(model)
        if stream:
            return _async_stream(self._gateway, parsed, pin, options)
        result = await self._gateway.acomplete(messages=parsed, model=pin, **options)
        return to_chat_completion(result)


def to_chat_completion(result: Response) -> ChatCompletion:
    usage = CompletionUsage(
        prompt_tokens=result.usage.input_tokens,
        completion_tokens=result.usage.output_tokens,
        total_tokens=result.usage.total_tokens,
    )
    return ChatCompletion(
        id=result.request_id,
        model=result.model_alias,
        choices=[
            Choice(
                index=0,
                message=ChoiceMessage(
                    role="assistant",
                    content=result.text or None,
                    tool_calls=_openai_tool_calls(result),
                ),
                finish_reason="tool_calls" if result.tool_calls else "stop",
            )
        ],
        usage=usage,
        route_reason=result.route_reason,
        cost_usd=result.cost_usd,
        request_id=result.request_id,
    )


def to_chat_chunk(delta: StreamDelta, *, index: int = 0) -> ChatCompletionChunk:
    content = delta.text or None
    finish = "stop" if delta.done else None
    usage = None
    if delta.usage is not None:
        usage = CompletionUsage(
            prompt_tokens=delta.usage.input_tokens,
            completion_tokens=delta.usage.output_tokens,
            total_tokens=delta.usage.total_tokens,
        )
    return ChatCompletionChunk(
        id=delta.request_id or "",
        model=delta.model_alias or "",
        choices=[
            Choice(
                index=index,
                message=ChoiceMessage(role="assistant", content=content),
                finish_reason=finish,
                delta=ChoiceDelta(content=content, role="assistant" if content else None),
            )
        ],
        usage=usage,
        route_reason=delta.route_reason,
        request_id=delta.request_id,
    )


def _prepare(
    messages: Sequence[Any],
    extra_body: Mapping[str, Any] | None,
    response_format: Any,
    kwargs: dict[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    options = call_options(extra_body)
    openai_opts, leftover = _openai_kwargs(kwargs)
    _merge_extra(options, leftover)
    options.update(openai_opts)
    if response_format is not None and "response_format" not in options:
        mapped = _map_response_format(response_format)
        if mapped is not None:
            options["response_format"] = mapped
    return as_user_messages(messages), options


def _openai_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    options: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    rf = kwargs.pop("response_format", None)
    mapped = _map_response_format(rf)
    if mapped is not None:
        options["response_format"] = mapped
    for key in ("tools", "tool_choice", "temperature", "max_tokens", "top_p", "stop"):
        if key in kwargs and kwargs[key] is not None:
            extra[key] = kwargs.pop(key)
    extra.update({key: value for key, value in kwargs.items() if value is not None})
    return options, extra


def _map_response_format(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "")
        if kind in {"json_object", "json_schema", "json"}:
            return "json"
    return None


def _merge_extra(options: dict[str, Any], extra: dict[str, Any]) -> None:
    if not extra:
        return
    existing = dict(options.get("extra") or {})
    existing.update(extra)
    options["extra"] = existing


def _sync_stream(
    gateway: Routeway,
    messages: list[Any],
    model: str | None,
    options: dict[str, Any],
) -> Iterator[ChatCompletionChunk]:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        chunks = asyncio.run(_collect_stream(gateway, messages, model, options))
        return iter(chunks)
    result = gateway.complete(messages=messages, model=model, **options)
    return iter(
        [
            ChatCompletionChunk(
                id=result.request_id,
                model=result.model_alias,
                choices=[
                    Choice(
                        index=0,
                        message=ChoiceMessage(role="assistant", content=result.text),
                        finish_reason="stop",
                        delta=ChoiceDelta(content=result.text, role="assistant"),
                    )
                ],
                request_id=result.request_id,
                route_reason=result.route_reason,
            )
        ]
    )


async def _collect_stream(
    gateway: Routeway,
    messages: list[Any],
    model: str | None,
    options: dict[str, Any],
) -> list[ChatCompletionChunk]:
    out: list[ChatCompletionChunk] = []
    async for delta in gateway.astream(messages=messages, model=model, **options):
        out.append(to_chat_chunk(delta))
    return out


def _openai_tool_calls(result: Response) -> list[dict[str, Any]] | None:
    if not result.tool_calls:
        return None
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        for call in result.tool_calls
    ]


async def _async_stream(
    gateway: Routeway,
    messages: list[Any],
    model: str | None,
    options: dict[str, Any],
) -> AsyncIterator[ChatCompletionChunk]:
    async for delta in gateway.astream(messages=messages, model=model, **options):
        yield to_chat_chunk(delta)
