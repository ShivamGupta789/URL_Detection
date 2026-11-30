"""
Small in-memory helpers for the DNS endpoint: a TTL cache and a per-client rate limit.

Every /api/dns call makes this server send real DNS queries (up to ~5) to whatever
domain was typed. The cache avoids repeating them for popular domains, and the rate
limit stops one client from using the server to fire off queries in bulk. Both are
per process (gunicorn workers each have their own), which is enough for this app.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque


class TTLCache:
    def __init__(self, ttl: float, max_items: int = 512, clock=time.monotonic):
        self.ttl, self.max_items, self.clock = ttl, max_items, clock
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        """(value, age_seconds) or None."""
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            stored_at, value = hit
            age = self.clock() - stored_at
            if age > self.ttl:
                del self._data[key]
                return None
            return value, age

    def put(self, key, value):
        with self._lock:
            self._data[key] = (self.clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)


class RateLimiter:
    """At most `limit` calls per `window` seconds per key (sliding window)."""

    def __init__(self, limit: int, window: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """(allowed, seconds until the next call would be allowed)."""
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, round(self.window - (now - q[0]), 1)
            q.append(now)
            if len(self._hits) > 10_000:                    # forget idle clients
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0.0
