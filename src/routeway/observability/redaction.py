"""Scrub secrets and PII before payload capture."""

from __future__ import annotations

from routeway.guardrails.builtin import redact_pii


def redact_text(text: str) -> str:
    return redact_pii(text)


def maybe_payload(text: str | None, *, capture: bool) -> str | None:
    if not capture or text is None:
        return None
    return redact_text(text)
