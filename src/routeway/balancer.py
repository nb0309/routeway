"""In-process load balancer: WRR, EWMA least-latency, least-in-flight, 429 cooldowns."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict

from routeway.providers.openai_compat import DEFAULT_API_KEY_ENV
from routeway.types import LB_STRATEGIES, LoadBalancingStrategy, ModelSpec

DEFAULT_RETRY_AFTER_S = 30.0
EWMA_ALPHA = 0.3


def key_env_names(spec: ModelSpec) -> list[str]:
    names = spec.key_envs()
    if names:
        return names
    default = DEFAULT_API_KEY_ENV.get(spec.provider)
    return [default] if default else []


class Balancer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wrr_current: dict[str, float] = defaultdict(float)
        self._ewma: dict[tuple[str, str], float] = {}
        self._in_flight: dict[tuple[str, str], int] = defaultdict(int)
        self._cooldown_until: dict[tuple[str, str], float] = {}

    def pick_model(
        self, candidates: list[ModelSpec], strategy: LoadBalancingStrategy | str
    ) -> ModelSpec:
        if not candidates:
            raise ValueError("no candidates to load-balance")
        if len(candidates) == 1:
            return candidates[0]
        with self._lock:
            available = [spec for spec in candidates if self._available_keys_unlocked(spec)]
            pool = available or candidates
            if strategy == "least_latency":
                return min(
                    pool,
                    key=lambda spec: (self._model_ewma_unlocked(spec), -spec.weight, spec.alias),
                )
            if strategy == "least_in_flight":
                return min(
                    pool,
                    key=lambda spec: (
                        self._model_in_flight_unlocked(spec),
                        -spec.weight,
                        spec.alias,
                    ),
                )
            return self._wrr_pick_unlocked(pool)

    def pick_key(self, spec: ModelSpec, *, respect_rate_limits: bool) -> str | None:
        names = key_env_names(spec)
        if not names:
            return None
        with self._lock:
            present = [name for name in names if os.environ.get(name)]
            available = [
                name
                for name in present
                if not (
                    respect_rate_limits and self._is_cooling_unlocked(spec.alias, name)
                )
            ]
            if available:
                if len(available) == 1:
                    return available[0]
                return self._wrr_keys_unlocked(spec.alias, available)
            if present:
                return None
            return names[0]

    def acquire(self, alias: str, key_env: str | None) -> None:
        slot = (alias, key_env or "")
        with self._lock:
            self._in_flight[slot] += 1

    def release(self, alias: str, key_env: str | None) -> None:
        slot = (alias, key_env or "")
        with self._lock:
            self._in_flight[slot] = max(0, self._in_flight[slot] - 1)

    def note_latency(self, alias: str, key_env: str | None, ms: float) -> None:
        slot = (alias, key_env or "")
        with self._lock:
            prev = self._ewma.get(slot)
            self._ewma[slot] = ms if prev is None else EWMA_ALPHA * ms + (1.0 - EWMA_ALPHA) * prev

    def note_rate_limit(
        self, alias: str, key_env: str | None, retry_after_s: float | None
    ) -> None:
        slot = (alias, key_env or "")
        delay = DEFAULT_RETRY_AFTER_S if retry_after_s is None else max(0.0, retry_after_s)
        with self._lock:
            self._cooldown_until[slot] = time.monotonic() + delay

    def _is_cooling_unlocked(self, alias: str, key: str) -> bool:
        until = self._cooldown_until.get((alias, key))
        if until is None:
            return False
        if time.monotonic() >= until:
            del self._cooldown_until[(alias, key)]
            return False
        return True

    def _available_keys_unlocked(self, spec: ModelSpec) -> list[str]:
        return [
            name
            for name in key_env_names(spec)
            if os.environ.get(name) and not self._is_cooling_unlocked(spec.alias, name)
        ]

    def _model_ewma_unlocked(self, spec: ModelSpec) -> float:
        keys = self._available_keys_unlocked(spec) or key_env_names(spec) or [""]
        return min(self._ewma.get((spec.alias, key), 0.0) for key in keys)

    def _model_in_flight_unlocked(self, spec: ModelSpec) -> int:
        keys = key_env_names(spec) or [""]
        return sum(self._in_flight.get((spec.alias, key), 0) for key in keys)

    def _wrr_pick_unlocked(self, pool: list[ModelSpec]) -> ModelSpec:
        use = [spec for spec in pool if spec.weight > 0] or pool
        total = sum(max(spec.weight, 0.0) for spec in use)
        if total <= 0:
            return use[0]
        best = use[0]
        best_cw = float("-inf")
        for spec in use:
            self._wrr_current[spec.alias] += spec.weight
            current = self._wrr_current[spec.alias]
            if current > best_cw:
                best = spec
                best_cw = current
        self._wrr_current[best.alias] -= total
        return best

    def _wrr_keys_unlocked(self, alias: str, keys: list[str]) -> str:
        total = float(len(keys))
        best = keys[0]
        best_cw = float("-inf")
        for key in keys:
            slot = f"{alias}::{key}"
            self._wrr_current[slot] += 1.0
            current = self._wrr_current[slot]
            if current > best_cw:
                best = key
                best_cw = current
        self._wrr_current[f"{alias}::{best}"] -= total
        return best


def validate_strategy(strategy: str) -> LoadBalancingStrategy:
    if strategy not in LB_STRATEGIES:
        allowed = ", ".join(LB_STRATEGIES)
        raise ValueError(f"Unknown load-balancing strategy {strategy!r}. Choose one of: {allowed}")
    return strategy  # type: ignore[return-value]
