"""Background sampling of live responses for eval scores."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from queue import Empty, Queue

from routeway.evals.scorers import online_scores
from routeway.observability.sinks import Sink
from routeway.types import Response


class OnlineSampler:
    def __init__(
        self,
        sink: Sink,
        *,
        sample_rate: float = 0.0,
        rng: random.Random | None = None,
        scorer: Callable[[str, Response], dict[str, float]] | None = None,
    ) -> None:
        self._sink = sink
        self._rate = max(0.0, min(1.0, sample_rate))
        self._rng = rng or random.Random()
        self._scorer = scorer or (lambda text, response: online_scores(text, response))
        self._queue: Queue[tuple[str, str, Response]] = Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if self._rate > 0:
            self._thread = threading.Thread(target=self._run, name="routeway-eval", daemon=True)
            self._thread.start()

    def maybe_sample(self, response: Response) -> None:
        if self._rate <= 0 or self._rng.random() >= self._rate:
            return
        self._queue.put((response.request_id, response.text, response))

    def flush(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                request_id, text, response = self._queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                scores = self._scorer(text, response)
                self._sink.update_eval(request_id, scores)
            finally:
                self._queue.task_done()
