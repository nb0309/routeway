from __future__ import annotations


def chat_response(
    text: str,
    *,
    model: str = "mock-model",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
