"""A small limit on how many hints the public demo gives, to protect the free LLM quota.

The free Groq plan has a daily token limit. Without a limit, one visitor (or a
script) could use it up in minutes and the demo would stop working for everyone.
"""
import time
from collections import deque


class RateLimiter:
    """Allows at most `limit` calls in any `window` seconds (a sliding window).

    It lives in memory, so it resets when the server restarts. That is fine for
    one small demo instance; several instances would need a shared store like Redis."""

    def __init__(self, limit, window, clock=time.monotonic):
        if limit < 1 or window <= 0:
            raise ValueError("limit must be at least 1 and window must be positive")
        self.limit = limit
        self.window = window
        self.clock = clock
        self.calls = deque()          # start times of the allowed calls, oldest first

    def allow(self):
        """True, and the call is counted, if the limit is not reached yet."""
        now = self.clock()
        while self.calls and self.calls[0] <= now - self.window:
            self.calls.popleft()
        if len(self.calls) >= self.limit:
            return False          # not added, so clicking again doesn't extend the wait
        self.calls.append(now)
        return True

    def retry_after(self):
        """Seconds until the next call would be allowed (0 if it would be now)."""
        if len(self.calls) < self.limit:
            return 0
        leaves_at = self.calls[0] + self.window       # when the oldest call leaves the window
        return max(0, int(leaves_at - self.clock()) + 1)