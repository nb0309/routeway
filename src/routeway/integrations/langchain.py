"""LangChain ``BaseChatModel`` adapter (optional ``[langchain]`` extra).

Importing this module does not require ``langchain-core``. When the extra is
installed the class subclasses ``BaseChatModel`` so LCEL chains and tool binding
work; without it, ``invoke`` / ``ainvoke`` / ``stream`` still talk to Routeway.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from routeway.client import Routeway
from routeway.integrations._bridge import as_user_messages, goal_or_default, pin_or_auto
from routeway.types import Goal, Message, Response

_LCBase: type[Any] = object
try:
    from langchain_core.language_models.chat_models import BaseChatModel

    _LCBase = BaseChatModel
except ImportError:  # pragma: no cover - optional extra
    pass


class _SimpleAIMessage:
    def __init__(
        self,
        content: str,
        *,
        model_alias: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        self.content = content
        self.type = "ai"
        self.role = "assistant"
        self.model_alias = model_alias
        self.tool_calls = tool_calls or []


class RoutewayChatModel(_LCBase):  # type: ignore[misc, unused-ignore]
    """Chat model that routes every call through a shared ``Routeway`` gateway."""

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
        resolved_goal: Goal = goal_or_default(goal) or "cheapest"
        extras = extra or {}
        if _LCBase is not object:
            try:
                super().__init__(
                    gateway=gateway, model=model, goal=resolved_goal, **kwargs
                )
            except Exception:
                try:
                    super().__init__(**kwargs)
                except Exception:
                    try:
                        super().__init__()
                    except Exception:
                        pass
        object.__setattr__(self, "gateway", gateway)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "goal", resolved_goal)
        object.__setattr__(self, "_call_extra", extras)

    @property
    def _llm_type(self) -> str:
        return "routeway"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "goal": self.goal}

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        result = self.gateway.complete(**self._call_kwargs(input, kwargs))
        return _ai_message(result)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        result = await self.gateway.acomplete(**self._call_kwargs(input, kwargs))
        return _ai_message(result)

    def stream(self, input: Any, config: Any = None, **kwargs: Any) -> Iterator[Any]:
        result = self.gateway.complete(**self._call_kwargs(input, kwargs))
        yield _ai_message(result)

    async def astream(self, input: Any, config: Any = None, **kwargs: Any) -> AsyncIterator[Any]:
        call = self._call_kwargs(input, kwargs)
        async for delta in self.gateway.astream(
            messages=call["messages"],
            model=call.get("model"),
            goal=call.get("goal"),
            extra=call.get("extra"),
        ):
            if delta.text:
                yield _ai_message_text(delta.text, model_alias=delta.model_alias)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> RoutewayChatModel:
        extra = dict(self._call_extra)
        extra["tools"] = [_tool_schema(tool) for tool in tools]
        extra.update(kwargs)
        return RoutewayChatModel(
            self.gateway,
            model=self.model,
            goal=self.goal,
            extra=extra,
        )

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        result = self.gateway.complete(**self._call_kwargs(messages, kwargs))
        return _chat_result(result)

    async def _agenerate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        result = await self.gateway.acomplete(**self._call_kwargs(messages, kwargs))
        return _chat_result(result)

    def _call_kwargs(self, input: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        extra = dict(self._call_extra)
        extra.update(kwargs.get("extra") or {})
        if "tools" in kwargs and kwargs["tools"] is not None:
            extra["tools"] = [_tool_schema(tool) for tool in kwargs["tools"]]
        options: dict[str, Any] = {
            "messages": _lc_input_to_messages(input),
            "model": pin_or_auto(kwargs.get("model") or self.model),
            "goal": goal_or_default(kwargs.get("goal") or self.goal),
        }
        if extra:
            options["extra"] = extra
        return options


def _lc_input_to_messages(value: Any) -> list[Message]:
    if isinstance(value, str):
        return as_user_messages(value)
    if isinstance(value, dict) and "messages" in value:
        return as_user_messages(value["messages"])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return as_user_messages(list(value))
    return as_user_messages(str(value))


def _ai_message(result: Response) -> Any:
    tool_calls = [
        {
            "id": call.id,
            "name": call.name,
            "args": _args_dict(call.arguments),
        }
        for call in result.tool_calls
    ]
    try:
        from langchain_core.messages import AIMessage

        return AIMessage(
            content=result.text,
            tool_calls=tool_calls,
            response_metadata={
                "model_alias": result.model_alias,
                "route_reason": result.route_reason,
                "cost_usd": result.cost_usd,
            },
        )
    except ImportError:
        return _SimpleAIMessage(
            result.text, model_alias=result.model_alias, tool_calls=tool_calls
        )


def _ai_message_text(text: str, *, model_alias: str | None) -> Any:
    try:
        from langchain_core.messages import AIMessageChunk

        return AIMessageChunk(content=text)
    except ImportError:
        return _SimpleAIMessage(text, model_alias=model_alias)


def _chat_result(result: Response) -> Any:
    try:
        from langchain_core.outputs import ChatGeneration, ChatResult

        message = _ai_message(result)
        return ChatResult(generations=[ChatGeneration(message=message)])
    except ImportError:
        return _SimpleAIMessage(result.text, model_alias=result.model_alias)


def _args_dict(arguments: str) -> dict[str, Any]:
    try:
        import json

        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tool_schema(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return dict(tool)
    name = getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
    description = getattr(tool, "description", "") or ""
    schema = getattr(tool, "args_schema", None)
    parameters: dict[str, Any]
    if schema is not None and hasattr(schema, "model_json_schema"):
        parameters = schema.model_json_schema()
    else:
        parameters = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": str(name),
            "description": str(description),
            "parameters": parameters,
        },
    }
