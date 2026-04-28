"""Per-user token budget tracking and enforcement.

Implements rate limiting based on token consumption. Each user
has a configurable daily/monthly budget. Requests that would
exceed the budget are rejected with a clear error.
Uses a sliding window counter for accurate rate tracking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum


class LimitPeriod(Enum):
    """Time period for rate limit windows."""

    MINUTE = 60
    HOUR = 3600
    DAY = 86400
    MONTH = 2592000  # 30 days


@dataclass
class TokenBudget:
    """Token budget configuration for a user tier."""

    max_tokens_per_day: int = 100_000
    max_tokens_per_minute: int = 10_000
    max_requests_per_minute: int = 20
    tier: str = "free"


# Predefined tier budgets
TIER_BUDGETS: dict[str, TokenBudget] = {
    "free": TokenBudget(
        max_tokens_per_day=50_000,
        max_tokens_per_minute=5_000,
        max_requests_per_minute=10,
        tier="free",
    ),
    "pro": TokenBudget(
        max_tokens_per_day=500_000,
        max_tokens_per_minute=20_000,
        max_requests_per_minute=60,
        tier="pro",
    ),
    "enterprise": TokenBudget(
        max_tokens_per_day=5_000_000,
        max_tokens_per_minute=100_000,
        max_requests_per_minute=200,
        tier="enterprise",
    ),
}


@dataclass
class UsageRecord:
    """A single token usage event."""

    tokens: int
    timestamp: float


@dataclass
class RateLimitResult:
    """Result of a rate limit check."""

    allowed: bool
    remaining_tokens_day: int = 0
    remaining_tokens_minute: int = 0
    remaining_requests_minute: int = 0
    retry_after_seconds: float = 0.0
    reason: str = ""


@dataclass
class SlidingWindowCounter:
    """Sliding window counter for rate limiting.

    Tracks events within a time window. More accurate than
    fixed windows at period boundaries.
    """

    window_seconds: float
    _events: list[UsageRecord] = field(default_factory=list, init=False)

    def add(self, tokens: int) -> None:
        """Record a usage event."""
        self._events.append(UsageRecord(tokens=tokens, timestamp=time.time()))
        self._prune()

    def _prune(self) -> None:
        """Remove events outside the window."""
        cutoff = time.time() - self.window_seconds
        self._events = [e for e in self._events if e.timestamp > cutoff]

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed in the current window."""
        self._prune()
        return sum(e.tokens for e in self._events)

    @property
    def request_count(self) -> int:
        """Number of requests in the current window."""
        self._prune()
        return len(self._events)

    @property
    def oldest_event_age(self) -> float:
        """Age of the oldest event in seconds."""
        self._prune()
        return (time.time() - self._events[0].timestamp) if self._events else 0.0


@dataclass
class UserRateLimiter:
    """Rate limiter for a single user across multiple time windows."""

    user_id: str
    budget: TokenBudget = field(default_factory=TokenBudget)
    _minute_window: SlidingWindowCounter = field(init=False)
    _day_window: SlidingWindowCounter = field(init=False)

    def __post_init__(self) -> None:
        self._minute_window = SlidingWindowCounter(LimitPeriod.MINUTE.value)
        self._day_window = SlidingWindowCounter(LimitPeriod.DAY.value)

    def check(self, estimated_tokens: int = 0) -> RateLimitResult:
        """Check if a request is allowed under current limits."""
        day_used = self._day_window.total_tokens
        minute_used = self._minute_window.total_tokens
        minute_requests = self._minute_window.request_count

        remaining_day = self.budget.max_tokens_per_day - day_used
        remaining_minute = self.budget.max_tokens_per_minute - minute_used
        remaining_requests = self.budget.max_requests_per_minute - minute_requests

        # Check request count limit
        if remaining_requests <= 0:
            retry = LimitPeriod.MINUTE.value - self._minute_window.oldest_event_age
            return RateLimitResult(
                allowed=False,
                remaining_tokens_day=remaining_day,
                remaining_tokens_minute=remaining_minute,
                remaining_requests_minute=0,
                retry_after_seconds=max(0, retry),
                reason="Request rate limit exceeded",
            )

        # Check minute token limit
        if minute_used + estimated_tokens > self.budget.max_tokens_per_minute:
            retry = LimitPeriod.MINUTE.value - self._minute_window.oldest_event_age
            return RateLimitResult(
                allowed=False,
                remaining_tokens_day=remaining_day,
                remaining_tokens_minute=max(0, remaining_minute),
                remaining_requests_minute=remaining_requests,
                retry_after_seconds=max(0, retry),
                reason="Minute token budget exceeded",
            )

        # Check daily token limit
        if day_used + estimated_tokens > self.budget.max_tokens_per_day:
            retry = LimitPeriod.DAY.value - self._day_window.oldest_event_age
            return RateLimitResult(
                allowed=False,
                remaining_tokens_day=max(0, remaining_day),
                remaining_tokens_minute=remaining_minute,
                remaining_requests_minute=remaining_requests,
                retry_after_seconds=max(0, retry),
                reason="Daily token budget exceeded",
            )

        return RateLimitResult(
            allowed=True,
            remaining_tokens_day=remaining_day - estimated_tokens,
            remaining_tokens_minute=remaining_minute - estimated_tokens,
            remaining_requests_minute=remaining_requests - 1,
        )

    def record_usage(self, tokens: int) -> None:
        """Record actual token usage after a request completes."""
        self._minute_window.add(tokens)
        self._day_window.add(tokens)

    @property
    def usage_summary(self) -> dict[str, int | str]:
        """Current usage summary."""
        return {
            "user_id": self.user_id,
            "tier": self.budget.tier,
            "tokens_used_today": self._day_window.total_tokens,
            "tokens_budget_today": self.budget.max_tokens_per_day,
            "tokens_used_minute": self._minute_window.total_tokens,
            "requests_minute": self._minute_window.request_count,
        }


@dataclass
class RateLimiterRegistry:
    """Registry of per-user rate limiters."""

    default_tier: str = "free"
    _limiters: dict[str, UserRateLimiter] = field(default_factory=dict, init=False)
    _user_tiers: dict[str, str] = field(default_factory=dict, init=False)

    def set_tier(self, user_id: str, tier: str) -> None:
        """Set a user's budget tier."""
        if tier not in TIER_BUDGETS:
            raise ValueError(f"Unknown tier: {tier}. Available: {list(TIER_BUDGETS)}")
        self._user_tiers[user_id] = tier
        self._limiters.pop(user_id, None)

    def get_limiter(self, user_id: str) -> UserRateLimiter:
        """Get or create a rate limiter for a user."""
        if user_id not in self._limiters:
            tier = self._user_tiers.get(user_id, self.default_tier)
            budget = TIER_BUDGETS.get(tier, TIER_BUDGETS["free"])
            self._limiters[user_id] = UserRateLimiter(user_id=user_id, budget=budget)
        return self._limiters[user_id]

    def check_and_record(self, user_id: str, tokens: int) -> RateLimitResult:
        """Check rate limit and record usage in one call."""
        limiter = self.get_limiter(user_id)
        result = limiter.check(tokens)
        if result.allowed:
            limiter.record_usage(tokens)
        return result


def _run_demo() -> None:
    """Demonstrate rate limiting with different tiers."""
    print("Rate Limiter Demo")
    print("=" * 50)

    registry = RateLimiterRegistry(default_tier="free")
    registry.set_tier("alice", "pro")

    for tier, budget in TIER_BUDGETS.items():
        print(f"  {tier}: {budget.max_tokens_per_day:,} tokens/day")

    for user_id in ["alice", "bob"]:
        limiter = registry.get_limiter(user_id)
        print(f"\n  {user_id} ({limiter.budget.tier}):")
        for i in range(12):
            result = registry.check_and_record(user_id, 500)
            if not result.allowed:
                print(f"    Request {i+1}: DENIED - {result.reason}")
                break
            if i % 4 == 0:
                print(f"    Request {i+1}: OK ({result.remaining_requests_minute} req left)")


if __name__ == "__main__":
    _run_demo()
