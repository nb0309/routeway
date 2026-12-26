"""Per-alias rolling-window circuit breaker with cooldown probes."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

from routeway.types import CircuitBreakerConfig


class CircuitBreaker:
    """Skip an alias after `failure_threshold` failures in `cooldown_seconds`.

    After the cooldown, one in-flight probe is allowed; success closes the
    circuit, failure opens it again. Not process-global — each Routeway owns one.
    """

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._open_until: dict[str, float] = {}
        self._probe_in_flight: set[str] = set()

    def is_open(self, alias: str, cfg: CircuitBreakerConfig) -> bool:
        del cfg
        with self._lock:
            return self._open_now_unlocked(alias)

    def acquire(self, alias: str, cfg: CircuitBreakerConfig, *, force: bool = False) -> bool:
        """Return True if this caller should make an HTTP attempt."""
        del cfg
        with self._lock:
            if self._open_now_unlocked(alias):
                if force and alias not in self._probe_in_flight:
                    self._probe_in_flight.add(alias)
                    return True
                return False
            until = self._open_until.get(alias)
            if until is not None:
                if alias in self._probe_in_flight:
                    return False
                self._probe_in_flight.add(alias)
            return True

    def release_probe(self, alias: str) -> None:
        """Drop a half-open probe reservation without changing open/closed state."""
        with self._lock:
            self._probe_in_flight.discard(alias)

    def note_success(self, alias: str) -> None:
        with self._lock:
            self._failures.pop(alias, None)
            self._open_until.pop(alias, None)
            self._probe_in_flight.discard(alias)

    def note_failure(self, alias: str, cfg: CircuitBreakerConfig) -> None:
        with self._lock:
            now = self._clock()
            window = float(cfg.cooldown_seconds)
            dq = self._failures[alias]
            dq.append(now)
            cutoff = now - window
            while dq and dq[0] < cutoff:
                dq.popleft()
            was_probe = alias in self._probe_in_flight
            self._probe_in_flight.discard(alias)
            if was_probe or len(dq) >= cfg.failure_threshold:
                self._open_until[alias] = now + window

    def _open_now_unlocked(self, alias: str) -> bool:
        until = self._open_until.get(alias)
        if until is None:
            return False
        if self._clock() >= until:
            return False
        return True
