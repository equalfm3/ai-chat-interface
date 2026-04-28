"""Incremental markdown parser: handles partial/streaming input.

Parses markdown as tokens arrive during streaming, maintaining
state across token boundaries. Handles code blocks, emphasis,
headers, lists, and links — even when formatting markers are
split across multiple tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator


class BlockType(Enum):
    """Types of markdown blocks."""

    PARAGRAPH = auto()
    HEADING = auto()
    CODE_BLOCK = auto()
    BLOCKQUOTE = auto()
    UNORDERED_LIST = auto()
    ORDERED_LIST = auto()
    HORIZONTAL_RULE = auto()


@dataclass
class MarkdownBlock:
    """A parsed markdown block element."""

    block_type: BlockType
    content: str
    level: int = 0
    language: str = ""
    complete: bool = True


@dataclass
class ParserState:
    """State machine for incremental markdown parsing.

    Tracks open blocks and pending formatting markers across
    token boundaries during streaming.
    """

    in_code_block: bool = False
    code_fence: str = ""
    code_language: str = ""
    code_content: list[str] = field(default_factory=list)
    pending_text: str = ""
    blocks: list[MarkdownBlock] = field(default_factory=list)


class IncrementalMarkdownParser:
    """Parses markdown incrementally as tokens stream in.

    Maintains a state machine that handles partial input.
    Code fences, emphasis markers, and other formatting can
    be split across multiple feed() calls.

    Example:
        parser = IncrementalMarkdownParser()
        parser.feed("# Hello")
        parser.feed(" World\\n")
        parser.feed("```python\\n")
        parser.feed("print('hi')\\n")
        parser.feed("```\\n")
        html = parser.render_html()
    """

    def __init__(self) -> None:
        self._state = ParserState()
        self._full_text = ""

    def feed(self, token: str) -> list[MarkdownBlock]:
        """Feed a new token into the parser. Returns newly completed blocks."""
        self._full_text += token
        self._state.pending_text += token
        return self._process_pending()

    def _process_pending(self) -> list[MarkdownBlock]:
        """Process pending text and extract complete blocks."""
        new_blocks: list[MarkdownBlock] = []
        text = self._state.pending_text

        while "\n" in text or (self._state.in_code_block and "```" in text):
            if self._state.in_code_block:
                new_blocks.extend(self._process_code_block(text))
                text = self._state.pending_text
                continue

            line, rest = text.split("\n", 1)
            text = rest
            self._state.pending_text = text

            block = self._parse_line(line)
            if block:
                new_blocks.append(block)

        self._state.pending_text = text
        return new_blocks

    def _process_code_block(self, text: str) -> list[MarkdownBlock]:
        """Handle text while inside a code block."""
        blocks: list[MarkdownBlock] = []
        fence = self._state.code_fence

        # Look for closing fence
        close_pattern = f"\n{fence}"
        if close_pattern in text:
            before, after = text.split(close_pattern, 1)
            self._state.code_content.append(before)
            content = "".join(self._state.code_content)

            blocks.append(MarkdownBlock(
                block_type=BlockType.CODE_BLOCK,
                content=content,
                language=self._state.code_language,
                complete=True,
            ))

            self._state.in_code_block = False
            self._state.code_content = []
            self._state.code_language = ""
            # Skip past the closing fence line
            if "\n" in after:
                _, after = after.split("\n", 1)
            else:
                after = ""
            self._state.pending_text = after
        else:
            self._state.code_content.append(text)
            self._state.pending_text = ""

        return blocks

    def _parse_line(self, line: str) -> MarkdownBlock | None:
        """Parse a single complete line into a block."""
        stripped = line.strip()
        if not stripped:
            return None

        # Code fence opening
        fence_match = re.match(r"^(`{3,}|~{3,})(\w*)", stripped)
        if fence_match:
            self._state.in_code_block = True
            self._state.code_fence = fence_match.group(1)
            self._state.code_language = fence_match.group(2)
            self._state.code_content = []
            return None

        # Heading
        heading_match = re.match(r"^(#{1,6})\s+(.+)", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            return MarkdownBlock(
                block_type=BlockType.HEADING,
                content=heading_match.group(2),
                level=level,
            )

        # Horizontal rule
        if re.match(r"^[-*_]{3,}\s*$", stripped):
            return MarkdownBlock(block_type=BlockType.HORIZONTAL_RULE, content="")

        # Blockquote
        if stripped.startswith(">"):
            content = stripped[1:].lstrip()
            return MarkdownBlock(block_type=BlockType.BLOCKQUOTE, content=content)

        # Unordered list
        if re.match(r"^[-*+]\s", stripped):
            content = re.sub(r"^[-*+]\s", "", stripped)
            return MarkdownBlock(block_type=BlockType.UNORDERED_LIST, content=content)

        # Ordered list
        ol_match = re.match(r"^(\d+)\.\s(.+)", stripped)
        if ol_match:
            return MarkdownBlock(
                block_type=BlockType.ORDERED_LIST,
                content=ol_match.group(2),
                level=int(ol_match.group(1)),
            )

        # Paragraph
        return MarkdownBlock(block_type=BlockType.PARAGRAPH, content=stripped)

    def render_html(self) -> str:
        """Render all parsed blocks to HTML."""
        # Flush any remaining pending text
        if self._state.pending_text.strip():
            block = self._parse_line(self._state.pending_text)
            if block:
                self._state.blocks.append(block)
            self._state.pending_text = ""

        parts: list[str] = []
        for block in self._state.blocks:
            parts.append(self._block_to_html(block))
        return "\n".join(parts)

    def _block_to_html(self, block: MarkdownBlock) -> str:
        """Convert a single block to HTML."""
        content = _inline_format(block.content)

        if block.block_type == BlockType.HEADING:
            tag = f"h{block.level}"
            return f"<{tag}>{content}</{tag}>"
        elif block.block_type == BlockType.CODE_BLOCK:
            lang_attr = f' class="language-{block.language}"' if block.language else ""
            escaped = block.content.replace("&", "&amp;").replace("<", "&lt;")
            return f"<pre><code{lang_attr}>{escaped}</code></pre>"
        elif block.block_type == BlockType.BLOCKQUOTE:
            return f"<blockquote><p>{content}</p></blockquote>"
        elif block.block_type == BlockType.UNORDERED_LIST:
            return f"<li>{content}</li>"
        elif block.block_type == BlockType.ORDERED_LIST:
            return f"<li>{content}</li>"
        elif block.block_type == BlockType.HORIZONTAL_RULE:
            return "<hr>"
        return f"<p>{content}</p>"

    def get_blocks(self) -> list[MarkdownBlock]:
        """Get all parsed blocks so far.

        Returns:
            List of parsed MarkdownBlock objects.
        """
        return list(self._state.blocks)

    @property
    def is_in_code_block(self) -> bool:
        """Whether the parser is currently inside a code block."""
        return self._state.in_code_block

    @property
    def full_text(self) -> str:
        """All text fed to the parser so far."""
        return self._full_text


def _inline_format(text: str) -> str:
    """Apply inline markdown formatting (bold, italic, code, links)."""
    # Inline code (must be first to avoid processing inside code)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    # Bold
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"__(.+?)__", r"<strong>\1</strong>", text)
    # Italic
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"_(.+?)_", r"<em>\1</em>", text)
    # Links
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def _run_demo() -> None:
    """Demonstrate incremental markdown parsing."""
    import argparse

    ap = argparse.ArgumentParser(description="Markdown Renderer")
    ap.add_argument("--input", default=None, help="Markdown text to render")
    args = ap.parse_args()

    print("Incremental Markdown Parser Demo")
    print("=" * 50)

    parser = IncrementalMarkdownParser()
    text = args.input.replace("\\n", "\n") if args.input else (
        "# Hello World\n\nThis is **bold** and *italic* text.\n\n"
        "```python\ndef greet(name):\n    return f'Hello, {name}!'\n```\n\n"
        "- Item one\n- Item two with `inline code`\n\n"
        "> A blockquote with [a link](https://example.com)\n"
    )

    for i in range(0, len(text), 8):
        new_blocks = parser.feed(text[i:i + 8])
        for block in new_blocks:
            parser._state.blocks.append(block)
            print(f"  [{block.block_type.name}] {block.content[:50]}")

    html = parser.render_html()
    print(f"\nHTML ({len(html)} chars):")
    for line in html.split("\n"):
        if line.strip():
            print(f"  {line}")


if __name__ == "__main__":
    _run_demo()
