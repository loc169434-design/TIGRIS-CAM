"""Three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED) per VLM model."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Thread-safe 3-state circuit breaker with cooldown and single-probe recovery."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0")

        self.name = name
        self.failure_threshold = int(failure_threshold)
        self.cooldown_s = float(cooldown_s)
        self._clock = clock

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._state

    def allow_request(self) -> bool:
        """Return True if a call is permitted, transitioning OPEN -> HALF_OPEN after cooldown."""
        now = self._clock()
        with self._lock:
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                if self._opened_at is not None and (now - self._opened_at) >= self.cooldown_s:
                    self._state = CircuitState.HALF_OPEN
                    self._probe_in_flight = True
                    return True
                return False

            # HALF_OPEN: allow only one concurrent probe request
            if not self._probe_in_flight:
                self._probe_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        """Reset circuit to CLOSED on a successful call."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            self._probe_in_flight = False

    def record_failure(self) -> None:
        """Record a transient failure (429 / 5xx / timeout) and open if threshold reached."""
        now = self._clock()
        with self._lock:
            self._probe_in_flight = False
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._consecutive_failures = self.failure_threshold
                return

            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now

    def snapshot(self) -> dict[str, str | int | float]:
        """Return health snapshot for `/health`."""
        now = self._clock()
        with self._lock:
            cooldown_remaining = 0.0
            if self._state == CircuitState.OPEN and self._opened_at is not None:
                cooldown_remaining = max(0.0, round(self.cooldown_s - (now - self._opened_at), 2))
            return {
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "cooldown_remaining_s": cooldown_remaining,
            }
