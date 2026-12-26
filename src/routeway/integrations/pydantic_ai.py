"""PydanticAI model adapter (optional ``[pydantic-ai]`` extra).

Passes structured ``output_type`` / schema through to Routeway so JSON-schema
guardrails and weak-light escalation run on the gateway. On a remaining schema
miss, retries once against an enabled heavy alias.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from routeway.client import Routeway
from routeway.integrations._bridge import as_user_messages, goal_or_default, pin_or_auto
from routeway.types import Goal, Message, ModelTier, Response

_PAIBase: type[Any] = object
try:
    from pydantic_ai.models import Model as _PydanticAIModel

    _PAIBase = _PydanticAIModel
except ImportError:  # pragma: no cover - optional extra
    pass


class RoutewayPydanticModel(_PAIBase):  # type: ignore[misc, unused-ignore]
    """PydanticAI-compatible model backed by a ``Routeway`` gateway."""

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
        if _PAIBase is not object:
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
    def model_name(self) -> str:
        return self.model or "routeway"

    @property
    def system(self) -> str:
        return "routeway"

    async def request(
        self,
        messages: Sequence[Any],
        model_settings: Any = None,
        model_request_parameters: Any = None,
    ) -> Any:
        schema = _schema_from_params(model_request_parameters)
        converted = _from_pydantic_ai_messages(messages)
        result = await self.gateway.acomplete(**self._options(converted, schema))
        if schema is not None and result.parsed is None:
            heavy = _first_heavy(self.gateway, excluding=result.model_alias)
            if heavy is not None:
                result = await self.gateway.acomplete(
                    **self._options(converted, schema, model=heavy)
                )
        return _to_model_response(result)

    def _options(
        self,
        messages: list[Message],
        schema: Any,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "messages": messages,
            "model": pin_or_auto(model or self.model),
            "goal": self.goal,
        }
        if self._call_extra:
            options["extra"] = dict(self._call_extra)
        if schema is not None:
            options["schema"] = schema
            options["response_format"] = "json"
        return options


def _schema_from_params(params: Any) -> Any:
    if params is None:
        return None
    for attr in ("output_type", "output_schema", "output_object", "output_ts_schema"):
        value = getattr(params, attr, None)
        if value is not None:
            return value
    return None


def _from_pydantic_ai_messages(messages: Sequence[Any]) -> list[Message]:
    if not messages:
        return []
    first = messages[0]
    if isinstance(first, (str, dict, Message)):
        return as_user_messages(list(messages))
    out: list[Message] = []
    for item in messages:
        parts = getattr(item, "parts", None)
        if not parts:
            role = str(getattr(item, "kind", None) or getattr(item, "role", "user"))
            content = str(getattr(item, "content", "") or getattr(item, "text", ""))
            out.append(Message(role=_role(role), content=content))
            continue
        texts: list[str] = []
        role = "user"
        for part in parts:
            part_kind = str(
                getattr(part, "part_kind", None)
                or getattr(part, "kind", None)
                or type(part).__name__
            ).lower()
            content = str(getattr(part, "content", "") or getattr(part, "text", "") or "")
            if "system" in part_kind:
                role = "system"
            elif "user" in part_kind or "prompt" in part_kind:
                role = "user"
            elif "text" in part_kind or "tool-return" in part_kind or "tool_return" in part_kind:
                if "tool-return" in part_kind or "tool_return" in part_kind:
                    role = "user"
                else:
                    role = "assistant"
            texts.append(content)
        out.append(Message(role=_role(role), content="".join(texts)))
    return out


def _role(value: str) -> str:
    if value in {"human", "user", "user-prompt", "user_prompt", "request"}:
        return "user"
    if value in {"ai", "assistant", "response", "model-response", "model_response"}:
        return "assistant"
    if "system" in value:
        return "system"
    return "user"


def _first_heavy(gateway: Routeway, *, excluding: str | None) -> str | None:
    for spec in gateway.registry.list_enabled():
        if spec.tier == ModelTier.HEAVY and spec.alias != excluding:
            return spec.alias
    return None


def _to_model_response(result: Response) -> Any:
    try:
        from pydantic_ai.messages import ModelResponse, TextPart

        kwargs: dict[str, Any] = {"parts": [TextPart(content=result.text)]}
        try:
            return ModelResponse(**kwargs, model_name=result.model_alias)
        except TypeError:
            return ModelResponse(**kwargs)
    except ImportError:
        return SimpleNamespace(
            parts=[SimpleNamespace(content=result.text, part_kind="text")],
            model_name=result.model_alias,
            kind="response",
            data=result.parsed,
        )
