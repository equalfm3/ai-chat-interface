"""Context window optimizer: truncation, pinning, summarization.

When a conversation exceeds the model's context window, this module
selects which messages to include. Implements multiple strategies:
truncation, sliding window with pinned messages, and summarization.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .tokenizer import Tokenizer


class Strategy(Enum):
    """Context window optimization strategies."""

    TRUNCATE = "truncate"
    SLIDING_WINDOW = "sliding_window"
    SUMMARIZE = "summarize"
    RELEVANCE = "relevance"


@dataclass
class ContextMessage:
    """A message with metadata for context optimization."""

    role: str
    content: str
    token_count: int
    pinned: bool = False
    relevance_score: float = 0.5
    message_index: int = 0

    def to_api_format(self) -> dict[str, str]:
        """Convert to LLM API message format."""
        return {"role": self.role, "content": self.content}


@dataclass
class ContextBudget:
    """Token budget for context window allocation."""

    max_context_tokens: int = 8192
    reserved_output_tokens: int = 1024
    system_prompt_tokens: int = 0

    @property
    def available_tokens(self) -> int:
        """Tokens available for conversation messages."""
        return self.max_context_tokens - self.reserved_output_tokens - self.system_prompt_tokens


@dataclass
class ContextWindowOptimizer:
    """Selects messages to fit within the context window.

    Applies the configured strategy to choose which messages
    to include, maximizing useful context within token limits.
    """

    budget: ContextBudget = field(default_factory=ContextBudget)
    strategy: Strategy = Strategy.SLIDING_WINDOW
    tokenizer: Tokenizer = field(default_factory=Tokenizer)

    def optimize(
        self,
        messages: list[ContextMessage],
        summarizer: Callable[[list[ContextMessage]], str] | None = None,
    ) -> list[ContextMessage]:
        """Select messages to fit within the context budget."""
        available = self.budget.available_tokens
        total = sum(m.token_count for m in messages)

        if total <= available:
            return messages

        if self.strategy == Strategy.TRUNCATE:
            return self._truncate(messages, available)
        elif self.strategy == Strategy.SLIDING_WINDOW:
            return self._sliding_window(messages, available)
        elif self.strategy == Strategy.SUMMARIZE:
            return self._summarize(messages, available, summarizer)
        elif self.strategy == Strategy.RELEVANCE:
            return self._relevance_select(messages, available)
        return messages

    def _truncate(self, messages: list[ContextMessage], budget: int) -> list[ContextMessage]:
        """Drop oldest messages until conversation fits."""
        if not messages:
            return []

        # Always keep first (system) and work backwards from end
        result: list[ContextMessage] = []
        used = 0

        # Reserve first message if it's a system prompt
        first = messages[0]
        if first.role == "system":
            result.append(first)
            used += first.token_count

        # Add messages from the end
        tail: list[ContextMessage] = []
        for msg in reversed(messages[1:] if first.role == "system" else messages):
            if used + msg.token_count <= budget:
                tail.append(msg)
                used += msg.token_count
            else:
                break

        result.extend(reversed(tail))
        return result

    def _sliding_window(self, messages: list[ContextMessage], budget: int) -> list[ContextMessage]:
        """Keep pinned messages and the most recent messages."""
        pinned = [m for m in messages if m.pinned]
        unpinned = [m for m in messages if not m.pinned]

        pinned_cost = sum(m.token_count for m in pinned)
        remaining = budget - pinned_cost

        if remaining <= 0:
            return pinned

        # Fill remaining budget from the end
        selected_unpinned: list[ContextMessage] = []
        used = 0
        for msg in reversed(unpinned):
            if used + msg.token_count <= remaining:
                selected_unpinned.append(msg)
                used += msg.token_count
            else:
                break

        # Merge and sort by original index
        all_selected = pinned + list(reversed(selected_unpinned))
        all_selected.sort(key=lambda m: m.message_index)
        return all_selected

    def _summarize(self, messages: list[ContextMessage], budget: int,
                   summarizer: Callable[[list[ContextMessage]], str] | None = None) -> list[ContextMessage]:
        """Replace dropped messages with a summary."""
        # Reserve tokens for the summary itself
        summary_budget = min(200, budget // 4)
        message_budget = budget - summary_budget

        # Determine which messages to keep vs drop
        kept = self._sliding_window(messages, message_budget)
        kept_ids = {id(m) for m in kept}
        dropped = [m for m in messages if id(m) not in kept_ids]

        if not dropped:
            return kept

        # Generate summary
        if summarizer:
            summary_text = summarizer(dropped)
        else:
            summary_text = self._default_summary(dropped)

        summary_tokens = self.tokenizer.count_tokens(summary_text)
        summary_msg = ContextMessage(
            role="system",
            content=f"[Summary of earlier conversation]\n{summary_text}",
            token_count=summary_tokens,
            pinned=True,
            message_index=-1,
        )

        result = [summary_msg] + kept
        result.sort(key=lambda m: m.message_index)
        return result

    def _default_summary(self, messages: list[ContextMessage]) -> str:
        """Generate a simple summary of dropped messages."""
        topics = [f"User asked: {m.content[:60]}" for m in messages if m.role == "user"]
        if not topics:
            return f"Previous conversation ({len(messages)} messages omitted)."
        return "Earlier: " + "; ".join(topics[:3]) + "."

    def _relevance_select(self, messages: list[ContextMessage], budget: int) -> list[ContextMessage]:
        """Select messages by relevance score (greedy knapsack)."""
        pinned = [m for m in messages if m.pinned]
        unpinned = [m for m in messages if not m.pinned]

        pinned_cost = sum(m.token_count for m in pinned)
        remaining = budget - pinned_cost

        # Sort by relevance (descending), break ties by recency
        scored = sorted(
            unpinned,
            key=lambda m: (m.relevance_score, m.message_index),
            reverse=True,
        )

        selected: list[ContextMessage] = []
        used = 0
        for msg in scored:
            if used + msg.token_count <= remaining:
                selected.append(msg)
                used += msg.token_count

        all_selected = pinned + selected
        all_selected.sort(key=lambda m: m.message_index)
        return all_selected

    def compute_stats(self, messages: list[ContextMessage]) -> dict[str, int]:
        """Compute context window utilization statistics."""
        total = sum(m.token_count for m in messages)
        return {
            "max_tokens": self.budget.max_context_tokens,
            "reserved_output": self.budget.reserved_output_tokens,
            "available": self.budget.available_tokens,
            "used": total,
            "remaining": max(0, self.budget.available_tokens - total),
            "message_count": len(messages),
            "pinned_count": sum(1 for m in messages if m.pinned),
        }


def _build_sample_conversation(tokenizer: Tokenizer) -> list[ContextMessage]:
    """Build a sample conversation for demonstration."""
    raw = [
        ("system", "You are a helpful coding assistant.", True),
        ("user", "How do I sort a list in Python?", False),
        ("assistant", "Use sorted() or list.sort(). sorted() returns a new list.", False),
        ("user", "What about sorting by a custom key?", False),
        ("assistant", "Pass a key function: sorted(items, key=lambda x: x.name).", False),
        ("user", "Can I sort in reverse order?", False),
        ("assistant", "Yes, use reverse=True: sorted(items, reverse=True).", False),
        ("user", "What is the time complexity?", False),
        ("assistant", "Timsort is O(n log n) average/worst, O(n) best case.", False),
        ("user", "Now explain merge sort in detail with pseudocode.", False),
    ]
    return [
        ContextMessage(role=r, content=c, token_count=tokenizer.count_tokens(c),
                       pinned=p, message_index=i, relevance_score=0.3 + 0.05 * i)
        for i, (r, c, p) in enumerate(raw)
    ]


def _run_demo() -> None:
    """Demonstrate context window optimization strategies."""
    parser = argparse.ArgumentParser(description="Context Window Optimizer")
    parser.add_argument("--strategy", default="sliding_window",
                        choices=["truncate", "sliding_window", "summarize", "relevance"])
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    print("Context Window Optimizer Demo")
    print("=" * 50)

    tokenizer = Tokenizer(model="gpt-4")
    messages = _build_sample_conversation(tokenizer)

    total_tokens = sum(m.token_count for m in messages)
    print(f"\nConversation: {len(messages)} messages, {total_tokens} tokens")
    print(f"Budget: {args.max_tokens} tokens (simulating a small window)")

    for strategy in Strategy:
        budget = ContextBudget(max_context_tokens=args.max_tokens, reserved_output_tokens=50)
        optimizer = ContextWindowOptimizer(
            budget=budget, strategy=strategy, tokenizer=tokenizer,
        )
        selected = optimizer.optimize(messages)
        selected_tokens = sum(m.token_count for m in selected)

        print(f"\n--- {strategy.value} ---")
        print(f"Selected: {len(selected)}/{len(messages)} messages, "
              f"{selected_tokens}/{total_tokens} tokens")
        for msg in selected:
            preview = msg.content[:50] + ("..." if len(msg.content) > 50 else "")
            pin = " 📌" if msg.pinned else ""
            print(f"  [{msg.role:9s}] ({msg.token_count:3d}t) {preview}{pin}")


if __name__ == "__main__":
    _run_demo()
