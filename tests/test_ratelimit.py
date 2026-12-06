import pytest

from tutor.ratelimit import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_allows_up_to_the_limit():
    limiter = RateLimiter(3, 60, clock=FakeClock())
    assert [limiter.allow() for _ in range(4)] == [True, True, True, False]


def test_old_calls_leave_the_window():
    clock = FakeClock()
    limiter = RateLimiter(2, 60, clock=clock)
    assert limiter.allow() and limiter.allow()
    clock.now += 30
    assert limiter.allow() is False
    clock.now += 30                      # the first two calls are now 60 s old
    assert limiter.allow() is True


def test_refused_calls_are_not_counted():
    clock = FakeClock()
    limiter = RateLimiter(1, 60, clock=clock)
    assert limiter.allow()
    for _ in range(5):
        assert limiter.allow() is False
    clock.now += 60
    assert limiter.allow() is True


def test_retry_after():
    clock = FakeClock()
    limiter = RateLimiter(2, 60, clock=clock)
    assert limiter.retry_after() == 0
    limiter.allow()
    clock.now += 10
    limiter.allow()
    assert limiter.retry_after() == 51  # the oldest call leaves the window in 50 s


@pytest.mark.parametrize("limit, window", [(0, 60), (5, 0), (5, -1)])
def test_bad_settings(limit, window):
    with pytest.raises(ValueError):
        RateLimiter(limit, window)