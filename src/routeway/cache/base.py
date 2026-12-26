"""Cache protocol for exact-match response reuse."""

from __future__ import annotations

from typing import Any, Protocol


class Cache(Protocol):
    def get(self, key: str) -> dict[str, Any] | None: ...

    def set(self, key: str, value: dict[str, Any]) -> None: ...

    def clear(self) -> None: ...


class NullCache:
    def get(self, key: str) -> dict[str, Any] | None:
        del key
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        del key, value

    def clear(self) -> None:
        return None
