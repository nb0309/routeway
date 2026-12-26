"""OpenAI-compatible chat completions over httpx (sync + async)."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from routeway.exceptions import ProviderError
from routeway.types import ChatResult, Message, ModelSpec, StreamDelta, ToolCall, Usage

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepinfra": "https://api.deepinfra.com/v1/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}

DEFAULT_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def resolve_base_url(spec: ModelSpec) -> str:
    if spec.base_url:
        return spec.base_url.rstrip("/")
    mapped = DEFAULT_BASE_URLS.get(spec.provider)
    if mapped:
        return mapped
    raise ProviderError(
        f"Provider {spec.provider!r} requires base_url on the model spec",
        retryable=False,
    )


def resolve_api_key_env(spec: ModelSpec) -> str | None:
    names = spec.key_envs()
    if names:
        for name in names:
            if os.environ.get(name):
                return name
        return names[0]
    return DEFAULT_API_KEY_ENV.get(spec.provider)


def _headers(spec: ModelSpec) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    env_name = resolve_api_key_env(spec)
    if env_name:
        key = os.environ.get(env_name)
        if key:
            headers["Authorization"] = f"Bearer {key}"
    return headers


def _payload(
    spec: ModelSpec,
    messages: list[Message],
    *,
    stream: bool,
    extra: Mapping[str, object] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": spec.model_id,
        "messages": [_message_payload(m) for m in messages],
    }
    if stream:
        body["stream"] = True
    if extra:
        body.update(dict(extra))
    return body


def parse_usage(data: Mapping[str, Any] | None) -> Usage:
    if not data:
        return Usage()
    prompt = data.get("prompt_tokens")
    completion = data.get("completion_tokens")
    total = data.get("total_tokens")
    return Usage(
        input_tokens=int(prompt) if prompt is not None else None,
        output_tokens=int(completion) if completion is not None else None,
        total_tokens=int(total) if total is not None else None,
    )


def parse_chat_response(data: Mapping[str, Any]) -> ChatResult:
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("empty content: no choices", retryable=True, kind="empty_response")
    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    tool_calls = parse_tool_calls(message.get("tool_calls"))
    if not str(text).strip() and not tool_calls:
        raise ProviderError("empty content", retryable=True, kind="empty_response")
    return ChatResult(
        text=str(text),
        provider_model=data.get("model"),
        usage=parse_usage(data.get("usage")),
        raw=dict(data),
        tool_calls=tool_calls,
    )


def parse_tool_calls(raw: object) -> list[ToolCall]:
    if not isinstance(raw, list):
        return []
    out: list[ToolCall] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function") if isinstance(item.get("function"), Mapping) else {}
        name = item.get("name") or (function.get("name") if isinstance(function, Mapping) else "")
        arguments = item.get("arguments")
        if arguments is None and isinstance(function, Mapping):
            arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {})
        if not name:
            continue
        out.append(
            ToolCall(id=str(item.get("id") or ""), name=str(name), arguments=arguments)
        )
    return out


def _message_payload(message: Message) -> dict[str, Any]:
    body: dict[str, Any] = {"role": message.role, "content": message.content or None}
    if message.tool_calls:
        body["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id:
        body["tool_call_id"] = message.tool_call_id
    if message.name:
        body["name"] = message.name
    if body["content"] is None and not message.tool_calls:
        body["content"] = ""
    return body


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def raise_for_http(
    status_code: int,
    body: str,
    headers: Mapping[str, str] | None = None,
) -> None:
    snippet = body[:500]
    retryable = status_code == 429 or status_code >= 500
    retry_after = parse_retry_after(headers) if status_code == 429 else None
    kind: str | None = None
    if status_code == 429:
        kind = "rate_limit"
    elif status_code >= 500:
        kind = "server_error"
    raise ProviderError(
        f"HTTP {status_code}: {snippet}",
        status_code=status_code,
        retryable=retryable,
        retry_after_s=retry_after,
        kind=kind,
    )


def _wrap_transport_error(exc: Exception) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError("timeout", retryable=True, kind="timeout")
    if isinstance(exc, httpx.RequestError):
        return ProviderError(f"connect error: {exc}", retryable=True, kind="timeout")
    return ProviderError(str(exc), retryable=True, kind="timeout")


class OpenAICompatProvider:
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
        url = resolve_base_url(spec) + "/chat/completions"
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
        url = resolve_base_url(spec) + "/chat/completions"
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
        url = resolve_base_url(spec) + "/chat/completions"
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
        """GET /models, falling back to a 1-token chat if the catalog is missing."""
        url = resolve_base_url(spec) + "/models"
        try:
            response = self._sync.get(url, headers=_headers(spec), timeout=timeout)
        except httpx.HTTPError as exc:
            raise _wrap_transport_error(exc) from exc
        if response.status_code == 404:
            self.chat(
                spec,
                [Message(role="user", content="ping")],
                timeout=timeout,
                extra={"max_tokens": 1},
            )
            return
        if response.status_code >= 400:
            raise_for_http(response.status_code, response.text, dict(response.headers))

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
        return parse_chat_response(data)

    async def _iter_sse_async(self, response: httpx.Response) -> AsyncIterator[StreamDelta]:
        pieces: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = Usage()
        provider_model: str | None = None
        async for line in response.aiter_lines():
            event = _parse_sse_line(line)
            if event is None:
                continue
            if event.done:
                break
            if event.model:
                provider_model = event.model
            if event.usage is not None:
                usage = event.usage
            if event.tool_calls:
                tool_calls = event.tool_calls
            if event.text:
                pieces.append(event.text)
                yield StreamDelta(text=event.text, provider_model=provider_model)
        text = "".join(pieces)
        if not text.strip() and not tool_calls:
            raise ProviderError("empty content", retryable=True, kind="empty_response")
        yield StreamDelta(
            text="",
            provider_model=provider_model,
            usage=usage,
            done=True,
            tool_calls=tool_calls,
        )


@dataclass
class _SseEvent:
    text: str = ""
    model: str | None = None
    usage: Usage | None = None
    done: bool = False
    tool_calls: list[ToolCall] | None = None


def _parse_sse_line(line: str) -> _SseEvent | None:
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return _SseEvent(done=True)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    choices = data.get("choices") or []
    delta_text = ""
    tool_calls: list[ToolCall] | None = None
    if choices:
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            delta_text = str(content)
        raw_calls = delta.get("tool_calls") or choice.get("message", {}).get("tool_calls")
        parsed_calls = parse_tool_calls(raw_calls)
        if parsed_calls:
            tool_calls = parsed_calls
    raw_model = data.get("model")
    model = str(raw_model) if raw_model is not None else None
    usage = parse_usage(data["usage"]) if data.get("usage") else None
    return _SseEvent(text=delta_text, model=model, usage=usage, tool_calls=tool_calls)


def iter_sse_lines(lines: Iterator[str]) -> Iterator[StreamDelta]:
    """Test helper that replays already-split SSE lines."""
    pieces: list[str] = []
    tool_calls: list[ToolCall] = []
    usage = Usage()
    provider_model: str | None = None
    for line in lines:
        event = _parse_sse_line(line)
        if event is None:
            continue
        if event.done:
            break
        if event.model:
            provider_model = event.model
        if event.usage is not None:
            usage = event.usage
        if event.tool_calls:
            tool_calls = event.tool_calls
        if event.text:
            pieces.append(event.text)
            yield StreamDelta(text=event.text, provider_model=provider_model)
    if not "".join(pieces).strip() and not tool_calls:
        raise ProviderError("empty content", retryable=True, kind="empty_response")
    yield StreamDelta(
        text="", provider_model=provider_model, usage=usage, done=True, tool_calls=tool_calls
    )
