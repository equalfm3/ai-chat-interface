"""Conversation CRUD: create, list, branch, archive.

Manages conversations as tree-structured message histories.
Supports branching (editing a previous message creates a fork),
multiple active paths, and persistent storage.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator


class Role(Enum):
    """Message roles in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """A single message in a conversation tree."""

    role: Role
    content: str
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_id: str | None = None
    token_count: int = 0
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "role": self.role.value,
            "content": self.content,
            "message_id": self.message_id,
            "parent_id": self.parent_id,
            "token_count": self.token_count,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Message:
        """Deserialize from dictionary."""
        return cls(
            role=Role(data["role"]),
            content=data["content"],
            message_id=data["message_id"],
            parent_id=data.get("parent_id"),
            token_count=data.get("token_count", 0),
            timestamp=data.get("timestamp", time.time()),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Conversation:
    """A tree-structured conversation with branching support."""

    conversation_id: str = field(default_factory=lambda: f"conv_{uuid.uuid4().hex[:8]}")
    title: str = "New Conversation"
    model: str = "gpt-4"
    created_at: float = field(default_factory=time.time)
    archived: bool = False
    _messages: dict[str, Message] = field(default_factory=dict, init=False)
    _children: dict[str | None, list[str]] = field(default_factory=dict, init=False)
    _active_leaf: str | None = field(default=None, init=False)

    def add_message(self, role: Role, content: str, parent_id: str | None = None,
                    token_count: int = 0) -> Message:
        """Add a message to the conversation tree."""
        if parent_id is None and self._active_leaf is not None:
            parent_id = self._active_leaf

        msg = Message(
            role=role, content=content, parent_id=parent_id,
            token_count=token_count,
        )
        self._messages[msg.message_id] = msg

        if parent_id not in self._children:
            self._children[parent_id] = []
        self._children[parent_id].append(msg.message_id)

        self._active_leaf = msg.message_id
        return msg

    def branch_from(self, message_id: str, role: Role, content: str,
                    token_count: int = 0) -> Message:
        """Create a branch by adding an alternative response."""
        if message_id not in self._messages:
            raise KeyError(f"Message {message_id} not found")
        parent = self._messages[message_id]
        return self.add_message(role, content, parent.parent_id, token_count)

    def active_path(self) -> list[Message]:
        """Get the currently active message sequence."""
        if not self._messages:
            return []

        # Find root messages (no parent)
        roots = self._children.get(None, [])
        if not roots:
            return []

        path: list[Message] = []
        current_id: str | None = roots[-1]  # Most recent root

        while current_id is not None:
            msg = self._messages.get(current_id)
            if msg is None:
                break
            path.append(msg)
            children = self._children.get(current_id, [])
            current_id = children[-1] if children else None

        return path

    def get_branch_points(self) -> list[tuple[str, int]]:
        """Find messages that have multiple children (branch points)."""
        return [
            (parent_id, len(children))
            for parent_id, children in self._children.items()
            if parent_id is not None and len(children) > 1
        ]

    @property
    def message_count(self) -> int:
        """Total number of messages across all branches."""
        return len(self._messages)

    @property
    def total_tokens(self) -> int:
        """Total tokens across all messages in the active path."""
        return sum(m.token_count for m in self.active_path())

    def to_dict(self) -> dict:
        """Serialize the entire conversation."""
        return {
            "conversation_id": self.conversation_id,
            "title": self.title,
            "model": self.model,
            "created_at": self.created_at,
            "archived": self.archived,
            "messages": [m.to_dict() for m in self._messages.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Conversation:
        """Deserialize a conversation from dictionary."""
        conv = cls(
            conversation_id=data["conversation_id"],
            title=data["title"],
            model=data.get("model", "gpt-4"),
            created_at=data.get("created_at", time.time()),
            archived=data.get("archived", False),
        )
        for msg_data in data.get("messages", []):
            msg = Message.from_dict(msg_data)
            conv._messages[msg.message_id] = msg
            parent = msg.parent_id
            if parent not in conv._children:
                conv._children[parent] = []
            conv._children[parent].append(msg.message_id)
            conv._active_leaf = msg.message_id
        return conv


@dataclass
class ConversationStore:
    """Persistent storage for conversations as JSON files."""

    storage_dir: Path = field(default_factory=lambda: Path("data/conversations"))

    def __post_init__(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save(self, conversation: Conversation) -> Path:
        """Save a conversation to disk."""
        path = self.storage_dir / f"{conversation.conversation_id}.json"
        path.write_text(json.dumps(conversation.to_dict(), indent=2))
        return path

    def load(self, conversation_id: str) -> Conversation | None:
        """Load a conversation from disk."""
        path = self.storage_dir / f"{conversation_id}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return Conversation.from_dict(data)

    def list_conversations(self, include_archived: bool = False) -> list[dict]:
        """List all stored conversations."""
        results: list[dict] = []
        for path in sorted(self.storage_dir.glob("conv_*.json")):
            data = json.loads(path.read_text())
            if not include_archived and data.get("archived", False):
                continue
            results.append({
                "conversation_id": data["conversation_id"],
                "title": data["title"],
                "model": data.get("model", "unknown"),
                "message_count": len(data.get("messages", [])),
                "created_at": data.get("created_at", 0),
            })
        return results

    def delete(self, conversation_id: str) -> bool:
        """Delete a conversation from storage."""
        path = self.storage_dir / f"{conversation_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False


def _run_demo() -> None:
    """Demonstrate conversation management with branching."""
    import argparse

    parser = argparse.ArgumentParser(description="Conversation Manager")
    parser.add_argument("--create", action="store_true", help="Create conversation")
    parser.add_argument("--list", action="store_true", help="List conversations")
    parser.add_argument("--title", default="Demo Chat", help="Title")
    args = parser.parse_args()

    print("Conversation Manager Demo")
    print("=" * 50)

    conv = Conversation(title=args.title, model="gpt-4")
    conv.add_message(Role.SYSTEM, "You are a helpful assistant.", token_count=6)
    conv.add_message(Role.USER, "What is 2+2?", token_count=5)
    msg_a = conv.add_message(Role.ASSISTANT, "The answer is 4.", token_count=5)

    for msg in conv.active_path():
        print(f"  [{msg.role.value}] {msg.content[:60]}")

    conv.branch_from(msg_a.message_id, Role.ASSISTANT,
                     "2 + 2 = 4. Basic arithmetic.", token_count=7)
    print(f"\nBranch points: {conv.get_branch_points()}")
    print(f"Total messages: {conv.message_count}, tokens: {conv.total_tokens}")

    restored = Conversation.from_dict(conv.to_dict())
    print(f"Round-trip: {restored.message_count} messages restored")


if __name__ == "__main__":
    _run_demo()
