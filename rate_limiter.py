from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager
from typing import Callable, ContextManager, Iterator


_INTERVAL_ENV_VAR = "GEMINI_MIN_REQUEST_INTERVAL_SECONDS"


class RateLimiter:
    def __init__(
        self,
        interval_seconds: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if interval_seconds is None:
            configured_interval = os.getenv(_INTERVAL_ENV_VAR, "4")
            try:
                interval_seconds = float(configured_interval)
            except ValueError as error:
                raise ValueError(
                    f"{_INTERVAL_ENV_VAR} must be a finite non-negative number"
                ) from error
        if not math.isfinite(interval_seconds) or interval_seconds < 0:
            raise ValueError(
                f"{_INTERVAL_ENV_VAR} must be a finite non-negative number"
            )

        self.interval_seconds = interval_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._last_start: float | None = None
        self._lock = threading.Lock()

    @contextmanager
    def request_slot(self) -> Iterator[None]:
        with self._lock:
            if self._last_start is not None:
                remaining = (
                    self._last_start + self.interval_seconds - self._clock()
                )
                if remaining > 0:
                    self._sleeper(remaining)
            self._last_start = self._clock()
            yield


_shared_limiter: RateLimiter | None = None
_shared_limiter_lock = threading.Lock()


def gemini_request_slot() -> ContextManager[None]:
    global _shared_limiter
    with _shared_limiter_lock:
        if _shared_limiter is None:
            _shared_limiter = RateLimiter()
        limiter = _shared_limiter
    return limiter.request_slot()
