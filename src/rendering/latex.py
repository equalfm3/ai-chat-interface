"""LaTeX math rendering: inline and block equations.

Parses LaTeX math expressions from markdown content and converts
them to HTML. Handles both inline math ($...$) and display math
($$...$$), with support for common LaTeX commands, Greek letters,
operators, and environments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto


class MathMode(Enum):
    """LaTeX math display modes."""

    INLINE = auto()   # $...$ — flows with text
    DISPLAY = auto()  # $$...$$ — centered on its own line


@dataclass
class MathExpression:
    """A parsed LaTeX math expression.

    Args:
        latex: Raw LaTeX source.
        mode: Inline or display mode.
        position: Character offset in the source text.
    """

    latex: str
    mode: MathMode
    position: int = 0


# Common LaTeX command → HTML/Unicode mappings
GREEK_LETTERS: dict[str, str] = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ",
    r"\iota": "ι", r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ",
    r"\nu": "ν", r"\xi": "ξ", r"\pi": "π", r"\rho": "ρ",
    r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ", r"\chi": "χ",
    r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ",
    r"\Psi": "Ψ", r"\Omega": "Ω",
}

MATH_OPERATORS: dict[str, str] = {
    r"\sum": "∑", r"\prod": "∏", r"\int": "∫",
    r"\partial": "∂", r"\nabla": "∇", r"\infty": "∞",
    r"\pm": "±", r"\times": "×", r"\div": "÷",
    r"\leq": "≤", r"\geq": "≥", r"\neq": "≠",
    r"\approx": "≈", r"\equiv": "≡", r"\sim": "∼",
    r"\in": "∈", r"\notin": "∉", r"\subset": "⊂",
    r"\supset": "⊃", r"\cup": "∪", r"\cap": "∩",
    r"\forall": "∀", r"\exists": "∃", r"\neg": "¬",
    r"\land": "∧", r"\lor": "∨", r"\implies": "⟹",
    r"\iff": "⟺", r"\to": "→", r"\mapsto": "↦",
    r"\cdot": "·", r"\ldots": "…", r"\cdots": "⋯",
    r"\langle": "⟨", r"\rangle": "⟩",
}

MATH_FUNCTIONS: dict[str, str] = {
    r"\log": "log", r"\ln": "ln", r"\exp": "exp",
    r"\sin": "sin", r"\cos": "cos", r"\tan": "tan",
    r"\max": "max", r"\min": "min", r"\sup": "sup",
    r"\inf": "inf", r"\lim": "lim", r"\arg": "arg",
    r"\det": "det", r"\dim": "dim",
}

FORMATTING: dict[str, tuple[str, str]] = {
    r"\mathbb": ('<span class="math-bb">', "</span>"),
    r"\mathcal": ('<span class="math-cal">', "</span>"),
    r"\mathbf": ("<b>", "</b>"),
    r"\mathrm": ('<span class="math-rm">', "</span>"),
    r"\text": ('<span class="math-text">', "</span>"),
    r"\textbf": ("<b>", "</b>"),
}


@dataclass
class LaTeXRenderer:
    """Renders LaTeX math expressions to HTML.

    Converts LaTeX notation to HTML with proper formatting.
    Supports Greek letters, operators, sub/superscripts,
    fractions, and common math environments.

    Args:
        use_unicode: Use Unicode symbols where possible.
    """

    use_unicode: bool = True
    _all_commands: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self._all_commands = {}
        self._all_commands.update(GREEK_LETTERS)
        self._all_commands.update(MATH_OPERATORS)

    def extract_math(self, text: str) -> list[MathExpression]:
        """Extract all math expressions from text.

        Finds both inline ($...$) and display ($$...$$) math.

        Args:
            text: Source text with LaTeX math.

        Returns:
            List of extracted MathExpression objects.
        """
        expressions: list[MathExpression] = []

        # Display math first ($$...$$)
        for match in re.finditer(r"\$\$(.+?)\$\$", text, re.DOTALL):
            expressions.append(MathExpression(
                latex=match.group(1).strip(),
                mode=MathMode.DISPLAY,
                position=match.start(),
            ))

        # Inline math ($...$), excluding already-matched display math
        display_ranges = {(e.position, e.position + len(e.latex) + 4) for e in expressions}
        for match in re.finditer(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", text):
            pos = match.start()
            if not any(s <= pos <= e for s, e in display_ranges):
                expressions.append(MathExpression(
                    latex=match.group(1).strip(),
                    mode=MathMode.INLINE,
                    position=pos,
                ))

        expressions.sort(key=lambda e: e.position)
        return expressions

    def render_expression(self, expr: MathExpression) -> str:
        """Render a single math expression to HTML.

        Args:
            expr: The math expression to render.

        Returns:
            HTML string.
        """
        html = self._latex_to_html(expr.latex)
        if expr.mode == MathMode.DISPLAY:
            return f'<div class="math-display">{html}</div>'
        return f'<span class="math-inline">{html}</span>'

    def render_text(self, text: str) -> str:
        """Replace all math expressions in text with HTML.

        Args:
            text: Source text with LaTeX math.

        Returns:
            Text with math expressions replaced by HTML.
        """
        expressions = self.extract_math(text)
        if not expressions:
            return text

        result = text
        # Replace in reverse order to preserve positions
        for expr in reversed(expressions):
            if expr.mode == MathMode.DISPLAY:
                original = f"$${expr.latex}$$"
            else:
                original = f"${expr.latex}$"
            html = self.render_expression(expr)
            result = result[:expr.position] + html + result[expr.position + len(original):]

        return result

    def _latex_to_html(self, latex: str) -> str:
        """Convert LaTeX notation to HTML.

        Args:
            latex: Raw LaTeX string.

        Returns:
            HTML representation.
        """
        html = latex

        # Replace commands with Unicode/HTML
        for cmd, replacement in self._all_commands.items():
            html = html.replace(cmd, replacement)

        # Math functions (rendered in roman)
        for cmd, name in MATH_FUNCTIONS.items():
            html = html.replace(cmd, f'<span class="math-fn">{name}</span>')

        # Formatting commands: \mathbb{R} → <span>R</span>
        for cmd, (open_tag, close_tag) in FORMATTING.items():
            pattern = re.escape(cmd) + r"\{([^}]+)\}"
            html = re.sub(pattern, f"{open_tag}\\1{close_tag}", html)

        # Fractions: \frac{a}{b}
        html = re.sub(
            r"\\frac\{([^}]+)\}\{([^}]+)\}",
            r'<span class="math-frac"><span class="num">\1</span>'
            r'<span class="den">\2</span></span>',
            html,
        )

        # Superscripts: x^{2} or x^2
        html = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", html)
        html = re.sub(r"\^(\w)", r"<sup>\1</sup>", html)

        # Subscripts: x_{i} or x_i
        html = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", html)
        html = re.sub(r"_(\w)", r"<sub>\1</sub>", html)

        # Square root: \sqrt{x}
        html = re.sub(r"\\sqrt\{([^}]+)\}", r"√(\1)", html)

        # Braces cleanup
        html = html.replace(r"\{", "{").replace(r"\}", "}")
        html = html.replace(r"\left", "").replace(r"\right", "")

        return html


def _run_demo() -> None:
    """Demonstrate LaTeX math rendering."""
    print("LaTeX Math Renderer Demo")
    print("=" * 50)

    renderer = LaTeXRenderer()

    # Individual expressions
    expressions = [
        (r"E = mc^2", MathMode.INLINE),
        (r"\sum_{i=1}^{n} x_i", MathMode.DISPLAY),
        (r"\frac{\partial f}{\partial x}", MathMode.INLINE),
        (r"\alpha + \beta = \gamma", MathMode.INLINE),
        (r"\int_{0}^{\infty} e^{-x^2} dx = \frac{\sqrt{\pi}}{2}", MathMode.DISPLAY),
        (r"\mathbb{R}^n \to \mathbb{R}", MathMode.INLINE),
        (r"\log(1 + x) \approx x", MathMode.INLINE),
        (r"\forall x \in S, \exists y : f(x) = y", MathMode.DISPLAY),
    ]

    print("\nRendered expressions:")
    for latex, mode in expressions:
        expr = MathExpression(latex=latex, mode=mode)
        html = renderer.render_expression(expr)
        mode_str = "inline " if mode == MathMode.INLINE else "display"
        print(f"\n  [{mode_str}] {latex}")
        print(f"  → {html}")

    # Full text with embedded math
    text = (
        "The loss function is $\\mathcal{L} = -\\sum_{i} y_i \\log(\\hat{y}_i)$. "
        "For gradient descent, we update weights: "
        "$$w_{t+1} = w_t - \\alpha \\nabla \\mathcal{L}(w_t)$$ "
        "where $\\alpha$ is the learning rate."
    )

    print("\n\nFull text rendering:")
    print(f"  Input: {text[:80]}...")
    extracted = renderer.extract_math(text)
    print(f"  Found {len(extracted)} math expressions:")
    for expr in extracted:
        print(f"    [{expr.mode.name}] {expr.latex}")

    rendered = renderer.render_text(text)
    print(f"\n  Output ({len(rendered)} chars):")
    # Show first 200 chars
    print(f"  {rendered[:200]}...")


if __name__ == "__main__":
    _run_demo()
