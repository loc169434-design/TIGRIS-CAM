"""Bounded-memory token bucket rate limiter keyed by device ID or client IP."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _BucketState:
    tokens: float
    last_refill: float


class TokenBucketRateLimiter:
    """Thread-safe token bucket limiter with bounded LRU key table."""

    def __init__(
        self,
        *,
        burst: float = 10.0,
        refill_per_sec: float = 0.5,
        max_keys: int = 2048,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if burst <= 0.0:
            raise ValueError("burst must be > 0")
        if refill_per_sec <= 0.0:
            raise ValueError("refill_per_sec must be > 0")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")

        self.burst = float(burst)
        self.refill_per_sec = float(refill_per_sec)
        self.max_keys = int(max_keys)
        self._clock = clock
        self._buckets: OrderedDict[str, _BucketState] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Attempt to consume `cost` tokens for `key`.

        Returns `(allowed, retry_after_seconds)`.
        """
        now = self._clock()
        with self._lock:
            state = self._buckets.get(key)
            if state is None:
                if len(self._buckets) >= self.max_keys:
                    self._buckets.popitem(last=False)
                state = _BucketState(tokens=self.burst, last_refill=now)
                self._buckets[key] = state
            else:
                elapsed = max(0.0, now - state.last_refill)
                state.tokens = min(self.burst, state.tokens + elapsed * self.refill_per_sec)
                state.last_refill = now
                self._buckets.move_to_end(key)

            if state.tokens >= cost:
                state.tokens -= cost
                return True, 0.0

            deficit = cost - state.tokens
            retry_after = deficit / self.refill_per_sec
            return False, retry_after

    def active_keys(self) -> int:
        """Return count of tracked client keys."""
        with self._lock:
            return len(self._buckets)
