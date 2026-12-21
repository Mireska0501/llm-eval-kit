"""Extract a model's final answer from free text.

LLMs rarely answer with a bare expression. Common conventions, in
priority order:

1. ``\\boxed{...}`` — the last boxed value wins.
2. ``Final answer: ...`` / ``Answer: ...`` — the text after the last
   such marker, first line only.
3. The last non-empty line, if it looks like a number or expression.

Everything is returned as a plain string (possibly LaTeX-flavoured);
:mod:`llm_eval_kit.checker` is responsible for parsing it.
"""

from __future__ import annotations

import re

_BOXED_RE = re.compile(r"\\boxed\s*\{")
_MARKER_RE = re.compile(r"(?i)(?:final\s+answer|answer)\s*[:=]\s*(.+)")
# A line that plausibly is a bare answer: digits, letters, operators,
# parentheses, spaces, decimal points, fractions, carets.
_BARE_ANSWER_RE = re.compile(r"^[0-9a-zA-Z\s\.\+\-\*/\^\(\)\[\]\{\}_=,]+$")


def _boxed_content(text: str, start: int) -> str | None:
    """Return the content of the ``\\boxed{`` starting at ``start``.

    Handles one level of nested braces, e.g. ``\\boxed{\\frac{1}{2}}``.
    """
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return None


def _last_boxed(text: str) -> str | None:
    result = None
    for match in _BOXED_RE.finditer(text):
        content = _boxed_content(text, match.end() - 1)
        if content is not None:
            result = content
    return result


def clean_latex(value: str) -> str:
    """Normalise common LaTeX fragments to plain SymPy syntax."""
    value = value.strip().strip("$").strip()
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\cdot", "*").replace("\\times", "*")
    value = value.replace("\\,", " ").replace("\\;", " ")
    # \frac{a}{b} -> (a)/(b); repeat for nested fractions.
    frac_re = re.compile(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
    while frac_re.search(value):
        value = frac_re.sub(r"(\1)/(\2)", value)
    value = value.replace("{", "(").replace("}", ")")
    value = re.sub(r"\s+", " ", value)
    return value.strip().rstrip(".")


def extract_answer(text: str | None) -> str | None:
    """Extract the final answer from model output, or ``None``.

    Returns ``None`` for empty input, or when no answer-like content
    can be found.
    """
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None

    boxed = _last_boxed(text)
    if boxed is not None and boxed.strip():
        return clean_latex(boxed)

    # Last "Final answer:" / "Answer:" marker, first line after it.
    marker_match = None
    for match in _MARKER_RE.finditer(text):
        marker_match = match
    if marker_match is not None:
        candidate = marker_match.group(1).strip().splitlines()[0].strip()
        if candidate:
            return clean_latex(candidate)

    # Last non-empty line, if it looks like a bare answer.
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        candidate = line.strip().strip("$").rstrip(".")
        if _BARE_ANSWER_RE.match(candidate) and any(c.isalnum() for c in candidate):
            # Skip lines that are full sentences.
            if len(candidate.split()) <= 6:
                return clean_latex(candidate)
    return None
