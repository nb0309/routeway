"""Redis cache backend. Import only when cache.backend is redis."""

from __future__ import annotations

import json
from typing import Any, Protocol


class RedisClient(Protocol):
    def get(self, key: str) -> bytes | str | None: ...

    def setex(self, key: str, time: int, value: str) -> object: ...

    def delete(self, *keys: str) -> object: ...


class RedisCache:
    def __init__(
        self,
        client: RedisClient,
        *,
        ttl_seconds: int = 3600,
        prefix: str = "routeway",
    ) -> None:
        self._client = client
        self._ttl = max(1, int(ttl_seconds))
        self._prefix = prefix.rstrip(":") + ":"

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = self._client.get(self._full_key(key))
        except Exception:
            return None
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        return data

    def set(self, key: str, value: dict[str, Any]) -> None:
        try:
            self._client.setex(self._full_key(key), self._ttl, json.dumps(value))
        except Exception:
            return None

    def clear(self) -> None:
        keys = self._matching_keys()
        if not keys:
            return None
        try:
            self._client.delete(*keys)
        except Exception:
            return None

    def _matching_keys(self) -> list[str]:
        pattern = f"{self._prefix}*"
        scan = getattr(self._client, "scan_iter", None)
        try:
            if callable(scan):
                return [str(item) for item in scan(match=pattern)]
            keys_fn = getattr(self._client, "keys", None)
            if callable(keys_fn):
                return [str(item) for item in keys_fn(pattern)]
        except Exception:
            return []
        return []
