import pytest

import rate_limiter


@pytest.fixture(autouse=True)
def zero_gemini_request_interval(monkeypatch):
    monkeypatch.setenv("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", "0")
    monkeypatch.setattr(rate_limiter, "_shared_limiter", None)
