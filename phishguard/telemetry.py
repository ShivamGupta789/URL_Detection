"""
Live server measurements for /dashboard: how long each stage of real requests took.

Only numbers are kept (milliseconds per stage and a count per verdict), never a link or a
domain, and only in memory: the last WINDOW timings per stage, reset when the app restarts.
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque

WINDOW = 500


def _pct(sorted_vals, q):
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, math.ceil(q / 100 * len(sorted_vals)) - 1))
    return sorted_vals[i]


class Telemetry:
    def __init__(self, window: int = WINDOW, clock=time.time):
        self.window = window
        self.clock = clock
        self.started = clock()
        self._lock = threading.Lock()
        self._ms = {}
        self._verdicts = Counter()
        self._requests = Counter()

    def record(self, stage: str, ms) -> None:
        if ms is None:
            return
        with self._lock:
            self._ms.setdefault(stage, deque(maxlen=self.window)).append(float(ms))

    def count(self, endpoint: str, verdict: str | None = None) -> None:
        with self._lock:
            self._requests[endpoint] += 1
            if verdict:
                self._verdicts[verdict] += 1

    def summary(self) -> dict:
        with self._lock:
            stages = {k: sorted(v) for k, v in self._ms.items()}
            verdicts, requests = dict(self._verdicts), dict(self._requests)
        return {
            "since": round(self.started),
            "uptime_s": round(self.clock() - self.started),
            "window": self.window,
            "requests": requests,
            "verdicts": verdicts,
            "stages": {k: {"n": len(v), "p50": round(_pct(v, 50), 2), "p95": round(_pct(v, 95), 2),
                           "max": round(v[-1], 2), "mean": round(sum(v) / len(v), 2)}
                       for k, v in stages.items() if v},
        }
