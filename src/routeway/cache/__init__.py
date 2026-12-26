"""Exact-match response cache backends."""

from __future__ import annotations

import os

from routeway.cache.base import Cache, NullCache
from routeway.cache.keys import cache_key
from routeway.cache.memory import MemoryCache
from routeway.exceptions import ConfigError
from routeway.types import CacheConfig


def make_cache(config: CacheConfig, *, redis_client: object | None = None) -> Cache:
    if not config.enabled:
        return NullCache()
    if config.backend == "memory":
        return MemoryCache(max_entries=config.max_entries, ttl_seconds=config.ttl_seconds)
    if config.backend != "redis":
        raise ConfigError(f"Unknown cache backend {config.backend!r}")
    if redis_client is not None:
        from routeway.cache.redis import RedisCache

        return RedisCache(
            redis_client,  # type: ignore[arg-type]
            ttl_seconds=config.ttl_seconds,
            prefix=config.key_prefix,
        )
    try:
        import redis as redis_lib
    except ImportError as exc:
        raise ConfigError(
            "cache.backend is 'redis' but the redis extra is not installed "
            "(pip install routeway[redis])"
        ) from exc
    url = os.environ.get(config.redis_url_env)
    if not url:
        raise ConfigError(
            f"cache.backend is 'redis' but env {config.redis_url_env} is missing"
        )
    from routeway.cache.redis import RedisCache

    return RedisCache(
        redis_lib.from_url(url), ttl_seconds=config.ttl_seconds, prefix=config.key_prefix
    )


__all__ = ["Cache", "MemoryCache", "NullCache", "cache_key", "make_cache"]
