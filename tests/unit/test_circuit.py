from __future__ import annotations

from routeway.circuit import CircuitBreaker
from routeway.types import CircuitBreakerConfig


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _cfg(*, threshold: int = 2, cooldown: float = 10) -> CircuitBreakerConfig:
    return CircuitBreakerConfig(failure_threshold=threshold, cooldown_seconds=int(cooldown))


def test_opens_after_threshold_and_skips() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(clock=clock)
    cfg = _cfg()
    assert breaker.acquire("llama", cfg) is True
    breaker.note_failure("llama", cfg)
    assert breaker.is_open("llama", cfg) is False
    breaker.note_failure("llama", cfg)
    assert breaker.is_open("llama", cfg) is True
    assert breaker.acquire("llama", cfg) is False


def test_probe_after_cooldown_success_closes() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(clock=clock)
    cfg = _cfg()
    breaker.note_failure("llama", cfg)
    breaker.note_failure("llama", cfg)
    clock.advance(10)
    assert breaker.is_open("llama", cfg) is False
    assert breaker.acquire("llama", cfg) is True
    assert breaker.acquire("llama", cfg) is False  # probe already in flight
    breaker.note_success("llama")
    assert breaker.is_open("llama", cfg) is False
    assert breaker.acquire("llama", cfg) is True


def test_probe_failure_reopens() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(clock=clock)
    cfg = _cfg()
    breaker.note_failure("llama", cfg)
    breaker.note_failure("llama", cfg)
    clock.advance(10)
    assert breaker.acquire("llama", cfg) is True
    breaker.note_failure("llama", cfg)
    assert breaker.is_open("llama", cfg) is True
    assert breaker.acquire("llama", cfg) is False


def test_force_probe_when_all_open() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(clock=clock)
    cfg = _cfg()
    breaker.note_failure("llama", cfg)
    breaker.note_failure("llama", cfg)
    assert breaker.acquire("llama", cfg, force=True) is True
    assert breaker.acquire("llama", cfg, force=True) is False
