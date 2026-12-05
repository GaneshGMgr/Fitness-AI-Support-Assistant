import threading
import time

import pytest

from rate_limiter import RateLimiter


def test_first_request_is_immediate_and_next_waits_for_configured_interval():
    current_time = [10.0]
    sleeps = []

    def clock():
        return current_time[0]

    def sleep(seconds):
        sleeps.append(seconds)
        current_time[0] += seconds

    limiter = RateLimiter(4, clock=clock, sleeper=sleep)
    starts = []

    with limiter.request_slot():
        starts.append(clock())
    with limiter.request_slot():
        starts.append(clock())

    assert starts == [10.0, 14.0]
    assert sleeps == [4.0]


def test_interval_is_configured_from_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", "0")

    assert RateLimiter().interval_seconds == 0


def test_default_interval_is_four_seconds(monkeypatch):
    monkeypatch.delenv("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", raising=False)

    assert RateLimiter().interval_seconds == 4


def test_concurrent_request_slots_remain_spaced():
    interval = 0.03
    limiter = RateLimiter(interval)
    barrier = threading.Barrier(4)
    start_times = []
    start_times_lock = threading.Lock()

    def make_request():
        barrier.wait()
        with limiter.request_slot():
            with start_times_lock:
                start_times.append(time.monotonic())

    threads = [threading.Thread(target=make_request) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    starts = sorted(start_times)
    assert len(starts) == 4
    assert all(
        later - earlier >= interval - 0.005
        for earlier, later in zip(starts, starts[1:])
    )


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "not-a-number"])
def test_invalid_interval_is_rejected(monkeypatch, value):
    monkeypatch.setenv("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", value)

    with pytest.raises(ValueError, match="GEMINI_MIN_REQUEST_INTERVAL_SECONDS"):
        RateLimiter()
