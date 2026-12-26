"""LlamaIndex ``CustomLLM`` adapter (optional ``[llamaindex]`` extra).

Works as a duck-typed LLM without ``llama-index-core``. When the extra is
installed the class subclasses ``CustomLLM`` so ``Settings.llm = ...`` is valid.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from routeway.client import Routeway
from routeway.integrations._bridge import as_user_messages, goal_or_default, pin_or_auto
from routeway.types import Goal, Response

_LIBase: type[Any] = object
try:
    from llama_index.core.llms.custom import CustomLLM

    _LIBase = CustomLLM
except ImportError:  # pragma: no cover - optional extra
    try:
        from llama_index.core.llms import CustomLLM as _CustomLLM

        _LIBase = _CustomLLM
    except ImportError:
        pass


class _CompletionResponse:
    def __init__(self, text: str, *, model_alias: str | None = None) -> None:
        self.text = text
        self.message = text
        self.model_alias = model_alias

    def __str__(self) -> str:
        return self.text


class RoutewayLlamaLLM(_LIBase):  # type: ignore[misc, unused-ignore]
    """LlamaIndex LLM that shares the Routeway registry, routing, and fallbacks."""

    gateway: Routeway
    model: str
    goal: Goal
    _call_extra: dict[str, Any]

    def __init__(
        self,
        gateway: Routeway,
        *,
        model: str = "auto",
        goal: str = "cheapest",
        extra: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if _LIBase is not object:
            try:
                super().__init__(**kwargs)
            except Exception:
                try:
                    super().__init__()
                except Exception:
                    pass
        object.__setattr__(self, "gateway", gateway)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "goal", goal_or_default(goal) or "cheapest")
        object.__setattr__(self, "_call_extra", extra or {})

    @property
    def metadata(self) -> Any:
        try:
            from llama_index.core.llms import LLMMetadata

            return LLMMetadata(model_name=self.model or "routeway", is_chat_model=True)
        except ImportError:
            return {"model_name": self.model or "routeway", "is_chat_model": True}

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Any:
        result = self.gateway.complete(**self._kwargs(prompt, kwargs))
        return _completion(result)

    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Any:
        result = await self.gateway.acomplete(**self._kwargs(prompt, kwargs))
        return _completion(result)

    def chat(self, messages: list[Any], **kwargs: Any) -> Any:
        result = self.gateway.complete(**self._kwargs(messages, kwargs))
        return _completion(result)

    async def achat(self, messages: list[Any], **kwargs: Any) -> Any:
        result = await self.gateway.acomplete(**self._kwargs(messages, kwargs))
        return _completion(result)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Iterator[Any]:
        result = self.gateway.complete(**self._kwargs(prompt, kwargs))
        yield _completion(result)

    def _kwargs(self, prompt_or_messages: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        extra = dict(self._call_extra)
        extra.update(kwargs.get("extra") or {})
        options: dict[str, Any] = {
            "messages": as_user_messages(prompt_or_messages),
            "model": pin_or_auto(kwargs.get("model") or self.model),
            "goal": goal_or_default(kwargs.get("goal") or self.goal),
        }
        if extra:
            options["extra"] = extra
        return options


def _completion(result: Response) -> Any:
    try:
        from llama_index.core.base.llms.types import CompletionResponse

        return CompletionResponse(text=result.text)
    except ImportError:
        try:
            from llama_index.core.llms import CompletionResponse

            return CompletionResponse(text=result.text)
        except ImportError:
            return _CompletionResponse(result.text, model_alias=result.model_alias)
