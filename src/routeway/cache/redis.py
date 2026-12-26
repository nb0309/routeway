"""Redis cache backend. Import only when cache.backend is redis."""

from __future__ import annotations

import json
from typing import Any, Protocol


class RedisClient(Protocol):
    def get(self, key: str) -> bytes | str | None: ...

    def setex(self, key: str, time: int, value: str) -> object: ...

    def delete(self, *keys: str) -> object: ...


class RedisCache:
    def __init__(self, client: RedisClient, *, ttl_seconds: int = 3600) -> None:
        self._client = client
        self._ttl = max(1, int(ttl_seconds))

    def get(self, key: str) -> dict[str, Any] | None:
        raw = self._client.get(key)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        return data

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._client.setex(key, self._ttl, json.dumps(value))

    def clear(self) -> None:
        return None
