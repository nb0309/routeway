"""In-process spend ledger with tag and model attribution."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Mapping
from typing import Any


class SpendLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0.0
        self._by_tag: dict[tuple[str, str], float] = defaultdict(float)
        self._by_model: dict[str, float] = defaultdict(float)

    @property
    def total(self) -> float:
        with self._lock:
            return self._total

    def record(
        self,
        cost_usd: float | None,
        *,
        tags: Mapping[str, str],
        model_alias: str,
    ) -> None:
        if cost_usd is None:
            return
        with self._lock:
            self._total += cost_usd
            self._by_model[model_alias] += cost_usd
            for key, value in tags.items():
                self._by_tag[(key, value)] += cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_tag: dict[str, dict[str, float]] = {}
            for (key, value), amount in self._by_tag.items():
                by_tag.setdefault(key, {})[value] = amount
            return {
                "total_usd": self._total,
                "by_tag": by_tag,
                "by_model": dict(self._by_model),
            }
