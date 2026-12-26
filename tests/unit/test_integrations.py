from __future__ import annotations

from types import SimpleNamespace

import pytest

from routeway.integrations._bridge import as_user_messages, call_options, pin_or_auto
from routeway.integrations.langchain import RoutewayChatModel
from routeway.integrations.llamaindex import RoutewayLlamaLLM
from routeway.integrations.openai import RoutewayAsyncOpenAI, RoutewayOpenAI
from routeway.integrations.pydantic_ai import RoutewayPydanticModel
from routeway.types import Message


def test_core_package_stays_framework_free() -> None:
    import routeway

    assert routeway.__version__ == "0.1.1"
    assert "openai" not in getattr(routeway, "__all__", ())


def test_pin_or_auto() -> None:
    assert pin_or_auto("auto") is None
    assert pin_or_auto(None) is None
    assert pin_or_auto("glm-heavy") == "glm-heavy"


def test_call_options_extracts_routeway_keys() -> None:
    options = call_options(
        {
            "goal": "fastest",
            "max_cost_usd": 0.01,
            "tags": {"feature": "x"},
            "temperature": 0.2,
        }
    )
    assert options["goal"] == "fastest"
    assert options["max_cost_usd"] == 0.01
    assert options["tags"] == {"feature": "x"}
    assert options["extra"] == {"temperature": 0.2}


def test_as_user_messages_from_strings_and_lc_style() -> None:
    assert as_user_messages("hello")[0] == Message(role="user", content="hello")

    class Human:
        type = "human"
        content = "ping"

    msgs = as_user_messages([Human(), {"role": "assistant", "content": "pong"}])
    assert msgs[0].role == "user"
    assert msgs[0].content == "ping"
    assert msgs[1].role == "assistant"


def test_openai_wrapper_create(gateway) -> None:  # type: ignore[no-untyped-def]
    client = RoutewayOpenAI(gateway=gateway)
    completion = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"goal": "cheapest"},
    )
    assert completion.choices[0].message.content is not None
    assert completion.choices[0].message.content.startswith("ok:")
    assert completion.model == "llama-light"
    assert completion.route_reason == "auto:cheapest"
    assert completion.usage.prompt_tokens == 10


def test_openai_wrapper_pin_and_stream(gateway) -> None:  # type: ignore[no-untyped-def]
    client = RoutewayOpenAI(gateway=gateway)
    completion = client.chat.completions.create(
        model="qwen-light",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.1,
    )
    assert "Qwen" in (completion.choices[0].message.content or "")
    chunks = list(
        client.chat.completions.create(
            model="llama-light",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    )
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert "ok:" in text


@pytest.mark.asyncio
async def test_openai_async_create_and_stream(gateway) -> None:  # type: ignore[no-untyped-def]
    client = RoutewayAsyncOpenAI(gateway=gateway)
    completion = await client.chat.completions.create(
        model="llama-light",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert completion.choices[0].message.content is not None
    stream = await client.chat.completions.create(
        model="llama-light",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    pieces: list[str] = []
    async for chunk in stream:
        if chunk.choices[0].delta.content:
            pieces.append(chunk.choices[0].delta.content)
    assert "".join(pieces).startswith("ok:")


def test_langchain_invoke_without_extra(gateway) -> None:  # type: ignore[no-untyped-def]
    llm = RoutewayChatModel(gateway=gateway, model="llama-light", goal="cheapest")
    result = llm.invoke("hi")
    assert result.content.startswith("ok:")
    bound = llm.bind_tools(
        [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    )
    assert bound._call_extra["tools"][0]["function"]["name"] == "lookup"


@pytest.mark.asyncio
async def test_langchain_ainvoke(gateway) -> None:  # type: ignore[no-untyped-def]
    llm = RoutewayChatModel(gateway=gateway, model="auto", goal="cheapest")
    result = await llm.ainvoke([{"role": "user", "content": "hi"}])
    assert result.content.startswith("ok:")


def test_llamaindex_complete_without_extra(gateway) -> None:  # type: ignore[no-untyped-def]
    llm = RoutewayLlamaLLM(gateway=gateway, model="llama-light")
    out = llm.complete("hi")
    assert out.text.startswith("ok:")
    chat = llm.chat([{"role": "user", "content": "hi"}])
    assert chat.text.startswith("ok:")


@pytest.mark.asyncio
async def test_pydantic_ai_request_without_extra(gateway) -> None:  # type: ignore[no-untyped-def]
    model = RoutewayPydanticModel(gateway=gateway, model="llama-light")
    msg = SimpleNamespace(parts=[SimpleNamespace(part_kind="user-prompt", content="hi")])
    result = await model.request([msg])
    assert result.parts[0].content.startswith("ok:")
    assert model.system == "routeway"


def test_langchain_subclass_when_installed() -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.chat_models import BaseChatModel

    assert issubclass(RoutewayChatModel, BaseChatModel)


def test_llamaindex_subclass_when_installed() -> None:
    pytest.importorskip("llama_index.core")
    from llama_index.core.llms.custom import CustomLLM

    assert issubclass(RoutewayLlamaLLM, CustomLLM)


def test_pydantic_ai_subclass_when_installed() -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models import Model

    assert issubclass(RoutewayPydanticModel, Model)
