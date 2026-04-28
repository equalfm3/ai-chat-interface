"""Token buffering: batch tokens for efficient delivery.

Instead of sending each token as a separate SSE event (high overhead),
this module buffers tokens and flushes them based on time intervals,
buffer size limits, or natural text boundaries (sentence ends, newlines).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable


@dataclass
class FlushPolicy:
    """Controls when the token buffer is flushed.

    Flushing occurs when ANY condition is met:
    - Time since last flush exceeds interval
    - Buffer size exceeds max_tokens
    - A natural boundary token is encountered

    Args:
        interval_ms: Max milliseconds between flushes.
        max_tokens: Max tokens to buffer before forced flush.
        boundary_chars: Characters that trigger immediate flush.
    """

    interval_ms: float = 50.0
    max_tokens: int = 5
    boundary_chars: set[str] = field(
        default_factory=lambda: {"\n", ".", "!", "?", ";", ":", "\n\n"}
    )

    def should_flush(
        self,
        buffer_size: int,
        ms_since_flush: float,
        last_token: str,
    ) -> bool:
        """Determine whether the buffer should be flushed.

        Args:
            buffer_size: Current number of buffered tokens.
            ms_since_flush: Milliseconds since last flush.
            last_token: The most recently buffered token.

        Returns:
            True if any flush condition is met.
        """
        if ms_since_flush >= self.interval_ms:
            return True
        if buffer_size >= self.max_tokens:
            return True
        stripped = last_token.rstrip()
        if stripped and stripped[-1] in self.boundary_chars:
            return True
        return False


@dataclass
class TokenBuffer:
    """Buffers incoming tokens and flushes them in batches.

    Reduces SSE overhead by combining multiple tokens into single
    events when they arrive faster than the flush interval.

    Args:
        policy: Flush policy controlling when batches are emitted.
    """

    policy: FlushPolicy = field(default_factory=FlushPolicy)
    _tokens: list[str] = field(default_factory=list, init=False)
    _last_flush_time: float = field(default_factory=lambda: time.monotonic() * 1000, init=False)
    _total_flushed: int = field(default=0, init=False)
    _total_received: int = field(default=0, init=False)

    def add(self, token: str) -> str | None:
        """Add a token to the buffer.

        Args:
            token: The token to buffer.

        Returns:
            Concatenated batch string if flush triggered, None otherwise.
        """
        self._tokens.append(token)
        self._total_received += 1

        now_ms = time.monotonic() * 1000
        ms_since = now_ms - self._last_flush_time

        if self.policy.should_flush(len(self._tokens), ms_since, token):
            return self.flush()
        return None

    def flush(self) -> str | None:
        """Force-flush the buffer.

        Returns:
            Concatenated tokens, or None if buffer was empty.
        """
        if not self._tokens:
            return None
        batch = "".join(self._tokens)
        self._total_flushed += len(self._tokens)
        self._tokens.clear()
        self._last_flush_time = time.monotonic() * 1000
        return batch

    @property
    def pending(self) -> int:
        """Number of tokens currently buffered."""
        return len(self._tokens)

    @property
    def stats(self) -> dict[str, int]:
        """Buffer statistics.

        Returns:
            Dict with received, flushed, and pending counts.
        """
        return {
            "received": self._total_received,
            "flushed": self._total_flushed,
            "pending": self.pending,
        }


async def buffered_stream(
    token_source: AsyncIterator[str],
    policy: FlushPolicy | None = None,
) -> AsyncIterator[str]:
    """Wrap a token source with buffering.

    Tokens are accumulated and yielded in batches according to
    the flush policy. Any remaining tokens are flushed at the end.

    Args:
        token_source: Async iterator yielding individual tokens.
        policy: Flush policy (uses defaults if None).

    Yields:
        Batched token strings.
    """
    buf = TokenBuffer(policy=policy or FlushPolicy())

    async for token in token_source:
        batch = buf.add(token)
        if batch is not None:
            yield batch

    # Flush any remaining tokens
    remainder = buf.flush()
    if remainder:
        yield remainder


async def _demo_source() -> AsyncIterator[str]:
    """Simulated fast token stream."""
    tokens = "The quick brown fox jumps over the lazy dog.".split()
    for i, word in enumerate(tokens):
        prefix = " " if i > 0 else ""
        await asyncio.sleep(0.01)  # Fast generation
        yield prefix + word


async def _run_demo() -> None:
    """Demonstrate token buffering with different policies."""
    print("Token Buffer Demo")
    print("=" * 50)

    # Aggressive buffering (large batches)
    print("\n1. Aggressive buffering (max_tokens=4, interval=100ms):")
    policy = FlushPolicy(interval_ms=100.0, max_tokens=4)
    batches: list[str] = []
    async for batch in buffered_stream(_demo_source(), policy):
        batches.append(batch)
        print(f"   Batch: {batch!r}")
    print(f"   Total batches: {len(batches)}")

    # Boundary-triggered flushing
    print("\n2. Boundary-triggered (flush on punctuation):")
    policy2 = FlushPolicy(interval_ms=1000.0, max_tokens=100)
    async for batch in buffered_stream(_demo_source(), policy2):
        print(f"   Batch: {batch!r}")

    # Per-token (no buffering)
    print("\n3. Per-token delivery (max_tokens=1):")
    policy3 = FlushPolicy(interval_ms=0.0, max_tokens=1)
    count = 0
    async for batch in buffered_stream(_demo_source(), policy3):
        count += 1
    print(f"   Delivered {count} individual batches")

    # Manual buffer usage
    print("\n4. Manual buffer stats:")
    buf = TokenBuffer(FlushPolicy(max_tokens=3))
    for token in ["Hello", " ", "world", "!", " How"]:
        result = buf.add(token)
        if result:
            print(f"   Flushed: {result!r}")
    remainder = buf.flush()
    if remainder:
        print(f"   Final flush: {remainder!r}")
    print(f"   Stats: {buf.stats}")


if __name__ == "__main__":
    asyncio.run(_run_demo())
