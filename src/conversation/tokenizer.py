"""Token counting: accurate budget tracking per message.

Provides model-specific token counting using tiktoken for OpenAI models
and a fallback heuristic for others. Accurate token counts are critical
for context window budgeting — underestimating causes API errors,
overestimating wastes context capacity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


class TokenEncoder(Protocol):
    """Protocol for token encoders."""

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        ...

    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs to text."""
        ...


# Model → tiktoken encoding name mapping
MODEL_ENCODINGS: dict[str, str] = {
    "gpt-4": "cl100k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-4o": "o200k_base",
    "gpt-3.5-turbo": "cl100k_base",
    "text-embedding-ada-002": "cl100k_base",
}

# Overhead tokens per message in chat format
# OpenAI adds ~4 tokens per message for role/formatting
CHAT_MESSAGE_OVERHEAD = 4
CHAT_REPLY_OVERHEAD = 3  # Every reply is primed with <|start|>assistant<|message|>


@dataclass
class HeuristicEncoder:
    """Fallback token encoder using word/character heuristics.

    Approximates token counts when tiktoken is unavailable.
    Uses the empirical ratio of ~4 characters per token for English.

    Args:
        chars_per_token: Average characters per token.
    """

    chars_per_token: float = 4.0

    def encode(self, text: str) -> list[int]:
        """Approximate tokenization by splitting on word boundaries.

        Args:
            text: Input text.

        Returns:
            List of pseudo-token IDs (sequential integers).
        """
        # Split on whitespace and punctuation boundaries
        pieces = re.findall(r"\w+|[^\w\s]|\s+", text)
        token_count = max(1, int(len(text) / self.chars_per_token))
        return list(range(token_count))

    def decode(self, tokens: list[int]) -> str:
        """Decode is not supported for heuristic encoder.

        Args:
            tokens: Token IDs (ignored).

        Returns:
            Placeholder string.
        """
        return f"<{len(tokens)} tokens>"


@dataclass
class Tokenizer:
    """Model-aware token counter with tiktoken integration.

    Tries to use tiktoken for accurate counts, falls back to
    heuristic estimation if tiktoken is not installed.

    Args:
        model: Model name for encoding selection.
    """

    model: str = "gpt-4"
    _encoder: TokenEncoder = field(init=False)
    _encoding_name: str = field(init=False)

    def __post_init__(self) -> None:
        self._encoding_name = MODEL_ENCODINGS.get(self.model, "cl100k_base")
        try:
            import tiktoken
            self._encoder = tiktoken.get_encoding(self._encoding_name)
        except (ImportError, Exception):
            self._encoder = HeuristicEncoder()

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string.

        Args:
            text: Input text.

        Returns:
            Number of tokens.
        """
        return len(self._encoder.encode(text))

    def count_message_tokens(self, role: str, content: str) -> int:
        """Count tokens for a chat message including overhead.

        Each message has formatting overhead (role markers, separators)
        that consumes tokens beyond the content itself.

        Args:
            role: Message role (system, user, assistant).
            content: Message content.

        Returns:
            Total tokens including overhead.
        """
        content_tokens = self.count_tokens(content)
        role_tokens = self.count_tokens(role)
        return content_tokens + role_tokens + CHAT_MESSAGE_OVERHEAD

    def count_conversation_tokens(
        self,
        messages: list[dict[str, str]],
    ) -> int:
        """Count total tokens for a conversation.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.

        Returns:
            Total token count including all overhead.
        """
        total = CHAT_REPLY_OVERHEAD  # Reply priming
        for msg in messages:
            total += self.count_message_tokens(
                msg.get("role", "user"),
                msg.get("content", ""),
            )
        return total

    def truncate_to_budget(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within a token budget.

        Args:
            text: Input text.
            max_tokens: Maximum allowed tokens.

        Returns:
            Truncated text that fits within the budget.
        """
        tokens = self._encoder.encode(text)
        if len(tokens) <= max_tokens:
            return text
        truncated_tokens = tokens[:max_tokens]
        try:
            return self._encoder.decode(truncated_tokens)
        except Exception:
            # Fallback: estimate character position
            ratio = max_tokens / max(len(tokens), 1)
            return text[:int(len(text) * ratio)]

    @property
    def encoding_name(self) -> str:
        """Name of the encoding being used."""
        return self._encoding_name

    @property
    def is_heuristic(self) -> bool:
        """Whether using heuristic (approximate) counting."""
        return isinstance(self._encoder, HeuristicEncoder)


def _run_demo() -> None:
    """Demonstrate token counting for different models and texts."""
    import argparse

    parser = argparse.ArgumentParser(description="Token Counter")
    parser.add_argument("--model", default="gpt-4", help="Model name")
    parser.add_argument("--text", default=None, help="Text to count")
    args = parser.parse_args()

    print("Token Counting Demo")
    print("=" * 50)

    tokenizer = Tokenizer(model=args.model)
    print(f"Model: {args.model}")
    print(f"Encoding: {tokenizer.encoding_name}")
    print(f"Heuristic mode: {tokenizer.is_heuristic}")

    # Count individual texts
    samples = [
        args.text or "How many tokens is this sentence?",
        "The quick brown fox jumps over the lazy dog.",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "こんにちは世界",  # Non-English text
    ]

    print("\nToken counts:")
    for text in samples:
        count = tokenizer.count_tokens(text)
        display = text[:50] + "..." if len(text) > 50 else text
        print(f"  {count:4d} tokens: {display!r}")

    # Count a conversation
    conversation = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Write a Python function to sort a list."},
        {"role": "assistant", "content": "Here's a simple sort:\n```python\ndef sort_list(items):\n    return sorted(items)\n```"},
        {"role": "user", "content": "Now make it sort in reverse order."},
    ]

    total = tokenizer.count_conversation_tokens(conversation)
    print(f"\nConversation ({len(conversation)} messages): {total} tokens")
    for msg in conversation:
        msg_tokens = tokenizer.count_message_tokens(msg["role"], msg["content"])
        print(f"  [{msg['role']:9s}] {msg_tokens:3d} tokens")

    # Truncation demo
    long_text = "This is a long text. " * 50
    original = tokenizer.count_tokens(long_text)
    truncated = tokenizer.truncate_to_budget(long_text, 20)
    after = tokenizer.count_tokens(truncated)
    print(f"\nTruncation: {original} → {after} tokens")
    print(f"  Truncated: {truncated[:60]}...")


if __name__ == "__main__":
    _run_demo()
