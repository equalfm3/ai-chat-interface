"""Backpressure handling: flow control when client is slow.

When a client can't consume tokens as fast as the LLM generates them,
this module applies backpressure to prevent unbounded memory growth.
Uses a bounded async queue with configurable overflow strategies.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Generic, TypeVar

T = TypeVar("T")


class OverflowStrategy(Enum):
    """What to do when the backpressure queue is full."""

    BLOCK = "block"       # Block the producer until space is available
    DROP_OLDEST = "drop_oldest"  # Drop the oldest item to make room
    DROP_NEWEST = "drop_newest"  # Drop the incoming item


@dataclass
class BackpressureStats:
    """Statistics for monitoring backpressure behavior.

    Args:
        produced: Total items produced.
        consumed: Total items consumed.
        dropped: Total items dropped due to overflow.
        blocked_ms: Total milliseconds the producer was blocked.
        peak_queue_size: Maximum queue depth observed.
    """

    produced: int = 0
    consumed: int = 0
    dropped: int = 0
    blocked_ms: float = 0.0
    peak_queue_size: int = 0

    @property
    def pressure_ratio(self) -> float:
        """Ratio of produced to consumed (>1 means producer is faster)."""
        return self.produced / max(self.consumed, 1)


@dataclass
class BackpressureQueue(Generic[T]):
    """Bounded async queue with configurable overflow handling.

    Sits between the token producer (LLM stream) and consumer
    (SSE connection to client). Applies backpressure when the
    consumer falls behind.

    Args:
        max_size: Maximum queue capacity.
        strategy: How to handle overflow.
    """

    max_size: int = 64
    strategy: OverflowStrategy = OverflowStrategy.BLOCK
    _queue: asyncio.Queue[T | None] = field(init=False)
    _stats: BackpressureStats = field(default_factory=BackpressureStats, init=False)
    _closed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._queue = asyncio.Queue(maxsize=self.max_size)

    async def put(self, item: T) -> bool:
        """Add an item to the queue, applying backpressure if full.

        Args:
            item: The item to enqueue.

        Returns:
            True if the item was enqueued, False if dropped.
        """
        self._stats.produced += 1

        if self.strategy == OverflowStrategy.BLOCK:
            start = time.monotonic()
            await self._queue.put(item)
            elapsed_ms = (time.monotonic() - start) * 1000
            self._stats.blocked_ms += elapsed_ms

        elif self.strategy == OverflowStrategy.DROP_OLDEST:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self._stats.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            await self._queue.put(item)

        elif self.strategy == OverflowStrategy.DROP_NEWEST:
            if self._queue.full():
                self._stats.dropped += 1
                return False
            await self._queue.put(item)

        current_size = self._queue.qsize()
        if current_size > self._stats.peak_queue_size:
            self._stats.peak_queue_size = current_size
        return True

    async def get(self) -> T | None:
        """Get the next item from the queue.

        Returns:
            The next item, or None if the queue is closed and empty.
        """
        item = await self._queue.get()
        if item is not None:
            self._stats.consumed += 1
        return item

    async def close(self) -> None:
        """Signal that no more items will be produced."""
        self._closed = True
        await self._queue.put(None)  # Sentinel

    @property
    def stats(self) -> BackpressureStats:
        """Current backpressure statistics."""
        return self._stats

    @property
    def current_size(self) -> int:
        """Current number of items in the queue."""
        return self._queue.qsize()

    @property
    def is_full(self) -> bool:
        """Whether the queue is at capacity."""
        return self._queue.full()


async def apply_backpressure(
    source: AsyncIterator[str],
    max_size: int = 64,
    strategy: OverflowStrategy = OverflowStrategy.BLOCK,
) -> AsyncIterator[str]:
    """Wrap a token source with backpressure control.

    Creates a bounded queue between the producer and consumer.
    The producer runs in a background task, and the consumer
    yields items as they're available.

    Args:
        source: Async iterator producing tokens.
        max_size: Maximum queue depth.
        strategy: Overflow handling strategy.

    Yields:
        Tokens from the source, with backpressure applied.
    """
    queue: BackpressureQueue[str] = BackpressureQueue(
        max_size=max_size, strategy=strategy,
    )

    async def _producer() -> None:
        try:
            async for item in source:
                await queue.put(item)
        finally:
            await queue.close()

    task = asyncio.create_task(_producer())

    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


@dataclass
class FlowController:
    """Monitors and adjusts flow between producer and consumer.

    Tracks throughput rates and provides recommendations for
    buffer sizing and flush intervals.

    Args:
        window_seconds: Time window for rate calculation.
    """

    window_seconds: float = 5.0
    _produce_times: list[float] = field(default_factory=list, init=False)
    _consume_times: list[float] = field(default_factory=list, init=False)

    def record_produce(self) -> None:
        """Record a production event."""
        now = time.monotonic()
        self._produce_times.append(now)
        self._trim(self._produce_times, now)

    def record_consume(self) -> None:
        """Record a consumption event."""
        now = time.monotonic()
        self._consume_times.append(now)
        self._trim(self._consume_times, now)

    def _trim(self, times: list[float], now: float) -> None:
        """Remove timestamps outside the measurement window."""
        cutoff = now - self.window_seconds
        while times and times[0] < cutoff:
            times.pop(0)

    @property
    def produce_rate(self) -> float:
        """Production rate in items per second."""
        if len(self._produce_times) < 2:
            return 0.0
        span = self._produce_times[-1] - self._produce_times[0]
        return (len(self._produce_times) - 1) / max(span, 0.001)

    @property
    def consume_rate(self) -> float:
        """Consumption rate in items per second."""
        if len(self._consume_times) < 2:
            return 0.0
        span = self._consume_times[-1] - self._consume_times[0]
        return (len(self._consume_times) - 1) / max(span, 0.001)

    @property
    def is_backpressured(self) -> bool:
        """Whether the producer is outpacing the consumer."""
        return self.produce_rate > self.consume_rate * 1.2


async def _fast_producer() -> AsyncIterator[str]:
    """Simulated fast LLM generating tokens quickly."""
    for i in range(30):
        await asyncio.sleep(0.01)
        yield f"token_{i}"


async def _run_demo() -> None:
    """Demonstrate backpressure handling."""
    print("Backpressure Demo")
    print("=" * 50)

    # 1. Blocking strategy with small queue
    print("\n1. BLOCK strategy (queue_size=4):")
    count = 0
    async for token in apply_backpressure(
        _fast_producer(), max_size=4, strategy=OverflowStrategy.BLOCK,
    ):
        count += 1
        await asyncio.sleep(0.03)  # Slow consumer
    print(f"   Consumed {count} tokens (all delivered, producer blocked when full)")

    # 2. Drop-oldest strategy
    print("\n2. DROP_OLDEST strategy (queue_size=4):")
    queue: BackpressureQueue[str] = BackpressureQueue(
        max_size=4, strategy=OverflowStrategy.DROP_OLDEST,
    )
    for i in range(10):
        await queue.put(f"item_{i}")
    await queue.close()
    received: list[str] = []
    while True:
        item = await queue.get()
        if item is None:
            break
        received.append(item)
    print(f"   Received: {received}")
    print(f"   Stats: dropped={queue.stats.dropped}, consumed={queue.stats.consumed}")

    # 3. Flow controller
    print("\n3. Flow controller monitoring:")
    fc = FlowController(window_seconds=2.0)
    for _ in range(20):
        fc.record_produce()
        await asyncio.sleep(0.01)
    for _ in range(10):
        fc.record_consume()
        await asyncio.sleep(0.02)
    print(f"   Produce rate: {fc.produce_rate:.1f}/s")
    print(f"   Consume rate: {fc.consume_rate:.1f}/s")
    print(f"   Backpressured: {fc.is_backpressured}")


if __name__ == "__main__":
    asyncio.run(_run_demo())
