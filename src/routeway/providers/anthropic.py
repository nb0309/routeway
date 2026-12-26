"""Anthropic Messages API over raw httpx (no SDK)."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from routeway.exceptions import ProviderError
from routeway.providers.openai_compat import (
    _wrap_transport_error,
    raise_for_http,
    resolve_api_key_env,
)
from routeway.types import ChatResult, Message, ModelSpec, StreamDelta, ToolCall, Usage

DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024


def resolve_base_url(spec: ModelSpec) -> str:
    if spec.base_url:
        return spec.base_url.rstrip("/")
    return DEFAULT_BASE_URL


def _headers(spec: ModelSpec) -> dict[str, str]:
    env_name = resolve_api_key_env(spec) or DEFAULT_API_KEY_ENV
    key = os_key(env_name)
    return {
        "Content-Type": "application/json",
        "x-api-key": key,
        "anthropic-version": ANTHROPIC_VERSION,
    }


def os_key(env_name: str) -> str:
    return os.environ.get(env_name, "")


def _split_messages(messages: list[Message]) -> tuple[str | None, list[dict[str, str]]]:
    system_parts = [m.content for m in messages if m.role == "system"]
    rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    system = "\n\n".join(system_parts) if system_parts else None
    return system, rest


def _payload(
    spec: ModelSpec,
    messages: list[Message],
    *,
    stream: bool,
    extra: Mapping[str, object] | None,
) -> dict[str, Any]:
    system, rest = _split_messages(messages)
    body: dict[str, Any] = {
        "model": spec.model_id,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "messages": rest,
    }
    if system:
        body["system"] = system
    if stream:
        body["stream"] = True
    if extra:
        body.update(dict(extra))
    return body


def parse_anthropic_usage(data: Mapping[str, Any] | None) -> Usage:
    if not data:
        return Usage()
    prompt = data.get("input_tokens")
    completion = data.get("output_tokens")
    return Usage(
        input_tokens=int(prompt) if prompt is not None else None,
        output_tokens=int(completion) if completion is not None else None,
        total_tokens=(
            int(prompt) + int(completion) if prompt is not None and completion is not None else None
        ),
    )


def parse_message_response(data: Mapping[str, Any]) -> ChatResult:
    blocks = data.get("content") or []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                texts.append(str(block.get("text") or ""))
            elif kind == "tool_use":
                arguments = block.get("input")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments or {})
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        arguments=arguments,
                    )
                )
    text = "".join(texts)
    if not text.strip() and not tool_calls:
        raise ProviderError("empty content", retryable=True, kind="empty_response")
    raw_model = data.get("model")
    return ChatResult(
        text=text,
        provider_model=str(raw_model) if raw_model is not None else None,
        usage=parse_anthropic_usage(
            data.get("usage") if isinstance(data.get("usage"), dict) else None
        ),
        raw=dict(data),
        tool_calls=tool_calls,
    )


class AnthropicProvider:
    def __init__(
        self,
        async_client: httpx.AsyncClient,
        sync_client: httpx.Client,
    ) -> None:
        self._async = async_client
        self._sync = sync_client

    def chat(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> ChatResult:
        url = resolve_base_url(spec) + "/v1/messages"
        try:
            response = self._sync.post(
                url,
                json=_payload(spec, messages, stream=False, extra=extra),
                headers=_headers(spec),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise _wrap_transport_error(exc) from exc
        return self._handle_json(response)

    async def achat(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> ChatResult:
        url = resolve_base_url(spec) + "/v1/messages"
        try:
            response = await self._async.post(
                url,
                json=_payload(spec, messages, stream=False, extra=extra),
                headers=_headers(spec),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise _wrap_transport_error(exc) from exc
        return self._handle_json(response)

    async def astream(
        self,
        spec: ModelSpec,
        messages: list[Message],
        *,
        timeout: float,
        extra: dict[str, object] | None = None,
    ) -> AsyncIterator[StreamDelta]:
        url = resolve_base_url(spec) + "/v1/messages"
        try:
            async with self._async.stream(
                "POST",
                url,
                json=_payload(spec, messages, stream=True, extra=extra),
                headers=_headers(spec),
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise_for_http(response.status_code, body, dict(response.headers))
                async for delta in self._iter_sse_async(response):
                    yield delta
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise _wrap_transport_error(exc) from exc

    def ping(self, spec: ModelSpec, *, timeout: float) -> None:
        self.chat(
            spec,
            [Message(role="user", content="ping")],
            timeout=timeout,
            extra={"max_tokens": 1},
        )

    def _handle_json(self, response: httpx.Response) -> ChatResult:
        if response.status_code >= 400:
            raise_for_http(response.status_code, response.text, dict(response.headers))
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError(
                "invalid JSON response", retryable=True, kind="empty_response"
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError("invalid JSON response", retryable=True, kind="empty_response")
        return parse_message_response(data)

    async def _iter_sse_async(self, response: httpx.Response) -> AsyncIterator[StreamDelta]:
        pieces: list[str] = []
        usage = Usage()
        provider_model: str | None = None
        event_name = ""
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            typ = str(data.get("type") or event_name)
            if typ == "message_start":
                message = data.get("message") or {}
                if isinstance(message, dict):
                    raw_model = message.get("model")
                    if raw_model is not None:
                        provider_model = str(raw_model)
                    raw_usage = message.get("usage")
                    if isinstance(raw_usage, dict):
                        usage = parse_anthropic_usage(raw_usage)
            elif typ == "content_block_delta":
                delta = data.get("delta") or {}
                text = ""
                if isinstance(delta, dict):
                    text = str(delta.get("text") or "")
                if text:
                    pieces.append(text)
                    yield StreamDelta(text=text, provider_model=provider_model)
            elif typ == "message_delta":
                raw_usage = data.get("usage")
                if isinstance(raw_usage, dict):
                    merged = parse_anthropic_usage(raw_usage)
                    usage = Usage(
                        input_tokens=merged.input_tokens or usage.input_tokens,
                        output_tokens=merged.output_tokens or usage.output_tokens,
                        total_tokens=merged.total_tokens or usage.total_tokens,
                    )
            elif typ == "message_stop":
                break
        if not "".join(pieces).strip():
            raise ProviderError("empty content", retryable=True, kind="empty_response")
        yield StreamDelta(
            text="",
            provider_model=provider_model,
            usage=usage,
            done=True,
        )
