"""Code block syntax highlighting for 20+ languages.

Provides syntax highlighting using Pygments for code blocks
extracted during markdown parsing. Supports language detection,
theme selection, and HTML output with CSS class annotations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Theme(Enum):
    """Available syntax highlighting themes."""

    MONOKAI = "monokai"
    GITHUB = "github"
    DRACULA = "dracula"
    ONE_DARK = "one-dark"
    SOLARIZED = "solarized"


# Token types for syntax highlighting
class TokenType(Enum):
    """Lexical token types for syntax coloring."""

    KEYWORD = "keyword"
    STRING = "string"
    COMMENT = "comment"
    NUMBER = "number"
    OPERATOR = "operator"
    FUNCTION = "function"
    CLASS_NAME = "class"
    DECORATOR = "decorator"
    BUILTIN = "builtin"
    PLAIN = "plain"


# Language-specific keyword sets
LANGUAGE_KEYWORDS: dict[str, set[str]] = {
    "python": {
        "def", "class", "if", "elif", "else", "for", "while", "return",
        "import", "from", "as", "try", "except", "finally", "with",
        "yield", "lambda", "pass", "break", "continue", "raise",
        "async", "await", "True", "False", "None", "and", "or", "not",
        "in", "is", "global", "nonlocal", "assert",
    },
    "javascript": {
        "function", "const", "let", "var", "if", "else", "for", "while",
        "return", "class", "extends", "import", "export", "from",
        "async", "await", "try", "catch", "finally", "throw", "new",
        "this", "super", "typeof", "instanceof", "true", "false", "null",
        "undefined", "switch", "case", "default", "break", "continue",
        "yield", "of", "in", "delete", "void",
    },
    "typescript": {
        "function", "const", "let", "var", "if", "else", "for", "while",
        "return", "class", "extends", "implements", "interface", "type",
        "import", "export", "from", "async", "await", "try", "catch",
        "enum", "namespace", "abstract", "readonly", "private", "public",
        "protected", "static", "true", "false", "null", "undefined",
        "as", "is", "keyof", "typeof", "infer", "never", "unknown",
    },
    "rust": {
        "fn", "let", "mut", "const", "if", "else", "for", "while",
        "loop", "match", "return", "struct", "enum", "impl", "trait",
        "pub", "use", "mod", "crate", "self", "super", "async", "await",
        "move", "ref", "where", "type", "unsafe", "true", "false",
    },
    "go": {
        "func", "var", "const", "if", "else", "for", "range", "return",
        "struct", "interface", "type", "package", "import", "defer",
        "go", "chan", "select", "case", "default", "switch", "map",
        "true", "false", "nil", "break", "continue", "fallthrough",
    },
    "java": {
        "class", "interface", "extends", "implements", "public", "private",
        "protected", "static", "final", "abstract", "void", "int", "long",
        "double", "float", "boolean", "char", "byte", "short", "if",
        "else", "for", "while", "return", "new", "this", "super",
        "try", "catch", "finally", "throw", "throws", "import", "package",
        "true", "false", "null", "switch", "case", "default", "break",
    },
}

# Language aliases
LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python", "python3": "python",
    "js": "javascript", "jsx": "javascript",
    "ts": "typescript", "tsx": "typescript",
    "rs": "rust",
    "golang": "go",
    "rb": "ruby", "yml": "yaml",
    "sh": "bash", "shell": "bash", "zsh": "bash",
    "c++": "cpp", "c#": "csharp",
    "md": "markdown",
}

# Theme color maps (CSS class → color)
THEME_COLORS: dict[str, dict[str, str]] = {
    "monokai": {
        "keyword": "#f92672", "string": "#e6db74", "comment": "#75715e",
        "number": "#ae81ff", "function": "#a6e22e", "class": "#66d9ef",
        "decorator": "#f92672", "builtin": "#66d9ef", "operator": "#f92672",
    },
    "github": {
        "keyword": "#d73a49", "string": "#032f62", "comment": "#6a737d",
        "number": "#005cc5", "function": "#6f42c1", "class": "#6f42c1",
        "decorator": "#e36209", "builtin": "#005cc5", "operator": "#d73a49",
    },
}


@dataclass
class HighlightedToken:
    """A syntax-highlighted token.

    Args:
        text: The token text.
        token_type: Lexical category.
    """

    text: str
    token_type: TokenType


@dataclass
class SyntaxHighlighter:
    """Highlights code blocks with language-aware tokenization.

    Uses regex-based lexing for common patterns (keywords, strings,
    comments, numbers) and falls back to Pygments when available.

    Args:
        theme: Color theme to use.
    """

    theme: Theme = Theme.MONOKAI

    def highlight(self, code: str, language: str = "") -> str:
        """Highlight a code block and return HTML.

        Args:
            code: Source code text.
            language: Programming language identifier.

        Returns:
            HTML string with syntax highlighting spans.
        """
        lang = self._resolve_language(language)

        # Try Pygments first
        pygments_html = self._try_pygments(code, lang)
        if pygments_html:
            return pygments_html

        # Fallback: regex-based highlighting
        tokens = self._tokenize(code, lang)
        return self._render_tokens(tokens)

    def _resolve_language(self, language: str) -> str:
        """Resolve language aliases to canonical names.

        Args:
            language: Language identifier or alias.

        Returns:
            Canonical language name.
        """
        lang = language.lower().strip()
        return LANGUAGE_ALIASES.get(lang, lang)

    def _try_pygments(self, code: str, language: str) -> str | None:
        """Attempt highlighting with Pygments.

        Args:
            code: Source code.
            language: Language name.

        Returns:
            HTML string, or None if Pygments is unavailable.
        """
        try:
            from pygments import highlight
            from pygments.formatters import HtmlFormatter
            from pygments.lexers import get_lexer_by_name

            lexer = get_lexer_by_name(language)
            formatter = HtmlFormatter(nowrap=True, cssclass="highlight")
            return highlight(code, lexer, formatter)
        except Exception:
            return None

    def _tokenize(self, code: str, language: str) -> list[HighlightedToken]:
        """Tokenize code using regex patterns.

        Args:
            code: Source code.
            language: Language for keyword lookup.

        Returns:
            List of highlighted tokens.
        """
        keywords = LANGUAGE_KEYWORDS.get(language, set())
        tokens: list[HighlightedToken] = []
        pos = 0

        patterns = [
            (TokenType.COMMENT, r"#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/"),
            (TokenType.STRING, r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''),
            (TokenType.DECORATOR, r"@\w+"),
            (TokenType.NUMBER, r"\b\d+\.?\d*(?:e[+-]?\d+)?\b"),
            (TokenType.OPERATOR, r"[+\-*/%=<>!&|^~]+|->|=>"),
            (TokenType.FUNCTION, r"\b\w+(?=\s*\()"),
            (TokenType.PLAIN, r"\b\w+\b"),
            (TokenType.PLAIN, r"\S"),
        ]

        combined = "|".join(f"(?P<t{i}>{p})" for i, (_, p) in enumerate(patterns))
        for match in re.finditer(combined, code):
            # Find which group matched
            for i, (token_type, _) in enumerate(patterns):
                text = match.group(f"t{i}")
                if text is not None:
                    # Check if it's a keyword
                    if token_type == TokenType.PLAIN and text in keywords:
                        token_type = TokenType.KEYWORD
                    tokens.append(HighlightedToken(text=text, token_type=token_type))
                    break

        return tokens

    def _render_tokens(self, tokens: list[HighlightedToken]) -> str:
        """Render tokens to HTML with color spans.

        Args:
            tokens: Highlighted tokens.

        Returns:
            HTML string.
        """
        colors = THEME_COLORS.get(self.theme.value, THEME_COLORS["monokai"])
        parts: list[str] = []

        for token in tokens:
            escaped = (token.text.replace("&", "&amp;")
                       .replace("<", "&lt;").replace(">", "&gt;"))
            color = colors.get(token.token_type.value)
            if color and token.token_type != TokenType.PLAIN:
                parts.append(f'<span style="color:{color}">{escaped}</span>')
            else:
                parts.append(escaped)

        return "".join(parts)

    @staticmethod
    def supported_languages() -> list[str]:
        """List all supported language identifiers.

        Returns:
            Sorted list of language names and aliases.
        """
        langs = set(LANGUAGE_KEYWORDS.keys()) | set(LANGUAGE_ALIASES.keys())
        return sorted(langs)


def _run_demo() -> None:
    """Demonstrate syntax highlighting."""
    print("Syntax Highlighter Demo")
    print("=" * 50)

    hl = SyntaxHighlighter(theme=Theme.MONOKAI)
    samples = {
        "python": 'def fibonacci(n: int) -> int:\n    """Nth Fibonacci."""\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n',
        "javascript": 'async function fetchData(url) {\n    const resp = await fetch(url);\n    return resp.json();\n}\n',
        "rust": 'fn main() {\n    let nums: Vec<i32> = (1..=10).collect();\n    println!("Sum: {}", nums.iter().sum::<i32>());\n}\n',
    }

    print(f"Supported languages: {len(hl.supported_languages())}")
    for lang, code in samples.items():
        html = hl.highlight(code, lang)
        print(f"\n  [{lang}] {len(code)} chars → {len(html)} chars HTML")


if __name__ == "__main__":
    _run_demo()
