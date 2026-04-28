"""SSE connection management: event formatting, keep-alive, reconnection.

Implements the Server-Sent Events protocol for streaming LLM tokens
to clients. Handles event ID tracking for reconnection, keep-alive
pings, and proper SSE wire format encoding.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Callable


class EventType(Enum):
    """SSE event types for the chat streaming protocol."""

    TOKEN = "token"
    DONE = "done"
    ERROR = "error"
    PING = "ping"
    METADATA = "metadata"


@dataclass
class SSEEvent:
    """A single Server-Sent Event."""

    data: str | dict
    event_type: EventType = EventType.TOKEN
    event_id: int | None = None
    retry: int | None = None

    def encode(self) -> str:
        """Encode this event in SSE wire format."""
        lines: list[str] = []
        if self.event_id is not None:
            lines.append(f"id: {self.event_id}")
        if self.event_type != EventType.TOKEN:
            lines.append(f"event: {self.event_type.value}")
        if self.retry is not None:
            lines.append(f"retry: {self.retry}")

        payload = json.dumps(self.data) if isinstance(self.data, dict) else self.data
        for line in payload.split("\n"):
            lines.append(f"data: {line}")

        return "\n".join(lines) + "\n\n"


@dataclass
class SSEConnection:
    """Manages a single SSE connection to a client.

    Tracks event IDs for reconnection support and maintains
    a replay buffer for missed events.
    """

    connection_id: str
    buffer_size: int = 256
    keepalive_interval: float = 15.0
    _next_id: int = field(default=1, init=False)
    _buffer: list[SSEEvent] = field(default_factory=list, init=False)
    _active: bool = field(default=True, init=False)
    _last_activity: float = field(default_factory=time.monotonic, init=False)

    def create_event(self, data: str | dict, event_type: EventType = EventType.TOKEN) -> SSEEvent:
        """Create an event with an auto-assigned ID."""
        event = SSEEvent(data=data, event_type=event_type, event_id=self._next_id)
        self._next_id += 1
        self._buffer.append(event)
        if len(self._buffer) > self.buffer_size:
            self._buffer = self._buffer[-self.buffer_size:]
        self._last_activity = time.monotonic()
        return event

    def replay_from(self, last_event_id: int) -> list[SSEEvent]:
        """Get events after the given ID for reconnection replay."""
        return [e for e in self._buffer if e.event_id and e.event_id > last_event_id]

    def create_keepalive(self) -> SSEEvent:
        """Create a keep-alive ping event."""
        return SSEEvent(data="", event_type=EventType.PING)

    def close(self) -> None:
        """Mark this connection as closed."""
        self._active = False

    @property
    def active(self) -> bool:
        """Whether this connection is still active."""
        return self._active

    @property
    def idle_seconds(self) -> float:
        """Seconds since last activity on this connection."""
        return time.monotonic() - self._last_activity


class SSEHeaders:
    """Standard HTTP headers for SSE responses."""

    HEADERS = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


async def stream_tokens(
    token_source: AsyncIterator[str],
    connection: SSEConnection,
    on_complete: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Stream tokens from an LLM as SSE events.

    Reads tokens from the source, wraps each in an SSE event,
    and yields the encoded wire format. Sends a DONE event
    when the source is exhausted.

    Args:
        token_source: Async iterator yielding individual tokens.
        connection: SSE connection for event ID tracking.
        on_complete: Optional callback with the full response text.

    Yields:
        SSE-encoded strings ready to send to the client.
    """
    full_response: list[str] = []

    try:
        async for token in token_source:
            if not connection.active:
                break
            full_response.append(token)
            event = connection.create_event(
                data={"token": token, "id": connection._next_id - 1},
                event_type=EventType.TOKEN,
            )
            yield event.encode()

        done_event = connection.create_event(
            data={"status": "complete", "total_tokens": len(full_response)},
            event_type=EventType.DONE,
        )
        yield done_event.encode()

    except Exception as exc:
        error_event = connection.create_event(
            data={"error": str(exc)},
            event_type=EventType.ERROR,
        )
        yield error_event.encode()

    finally:
        if on_complete and full_response:
            on_complete("".join(full_response))
        connection.close()


@dataclass
class ConnectionPool:
    """Manages multiple SSE connections.

    Tracks active connections and handles cleanup of stale ones.

    Args:
        max_connections: Maximum concurrent connections.
        idle_timeout: Seconds before an idle connection is cleaned up.
    """

    max_connections: int = 1000
    idle_timeout: float = 300.0
    _connections: dict[str, SSEConnection] = field(default_factory=dict, init=False)

    def create(self, connection_id: str) -> SSEConnection:
        """Create and register a new SSE connection.

        Args:
            connection_id: Unique identifier for the connection.

        Returns:
            The new SSEConnection.

        Raises:
            RuntimeError: If pool is at capacity.
        """
        self._cleanup_stale()
        if len(self._connections) >= self.max_connections:
            raise RuntimeError(f"Connection pool full ({self.max_connections})")
        conn = SSEConnection(connection_id=connection_id)
        self._connections[connection_id] = conn
        return conn

    def get(self, connection_id: str) -> SSEConnection | None:
        """Retrieve a connection by ID.

        Args:
            connection_id: The connection to look up.

        Returns:
            The connection, or None if not found.
        """
        return self._connections.get(connection_id)

    def remove(self, connection_id: str) -> None:
        """Remove and close a connection.

        Args:
            connection_id: The connection to remove.
        """
        conn = self._connections.pop(connection_id, None)
        if conn:
            conn.close()

    def _cleanup_stale(self) -> None:
        """Remove connections that have been idle too long."""
        stale = [
            cid for cid, conn in self._connections.items()
            if not conn.active or conn.idle_seconds > self.idle_timeout
        ]
        for cid in stale:
            self._connections.pop(cid, None)

    @property
    def active_count(self) -> int:
        """Number of active connections."""
        return sum(1 for c in self._connections.values() if c.active)


async def _demo_token_source() -> AsyncIterator[str]:
    """Simulated LLM token stream for demonstration."""
    tokens = [
        "The", " answer", " to", " life", ",", " the", " universe",
        ",", " and", " everything", " is", " **42**", ".",
    ]
    for token in tokens:
        await asyncio.sleep(0.05)
        yield token


async def _run_demo() -> None:
    """Demonstrate SSE streaming with simulated tokens."""
    pool = ConnectionPool(max_connections=100)
    conn = pool.create("demo-conn-001")

    print("SSE Streaming Demo")
    print("=" * 50)
    print(f"Headers: {SSEHeaders.HEADERS}")

    collected: list[str] = []
    async for encoded in stream_tokens(
        _demo_token_source(), conn,
        on_complete=lambda text: collected.append(text),
    ):
        print(encoded, end="")

    print(f"\nFull response: {collected[0] if collected else '(empty)'}")
    replay = conn.replay_from(5)
    print(f"Replay from event 5: {len(replay)} events")


if __name__ == "__main__":
    asyncio.run(_run_demo())
