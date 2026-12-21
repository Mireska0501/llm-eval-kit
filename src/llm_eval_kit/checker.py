"""SymPy-based answer equivalence checking.

Two answers are equivalent when SymPy can show their difference
simplifies to zero (so ``(x+2)*(x+3)`` matches ``x**2 + 5*x + 6``),
or when both are numbers within a small tolerance. Unparseable
input falls back to normalised string comparison, and never raises.
"""

from __future__ import annotations

from sympy import Symbol, simplify
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMATIONS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)

# Symbols a task answer may use. Declared explicitly so ``x`` in a
# predicted answer and ``x`` in the ground truth are the same object.
_SYMBOLS = {name: Symbol(name) for name in ("x", "y", "z", "a", "b", "t")}

_NUMERIC_TOLERANCE = 1e-6


def parse_expr_or_none(text: str):
    """Parse text to a SymPy expression, or return ``None``.

    Accepts ``^`` for powers and implicit multiplication (``2x``,
    ``(x+1)(x+2)``). Returns ``None`` instead of raising on bad input.
    """
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    # A bare "x = 2" answer: compare the right-hand side.
    if "=" in text and not any(op in text for op in ("<", ">")):
        parts = text.split("=", 1)
        if parts[0].strip().isalpha() and len(parts[0].strip()) <= 2:
            text = parts[1].strip()
    try:
        return parse_expr(
            text,
            local_dict=dict(_SYMBOLS),
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except Exception:
        return None


def _normalise(text: str) -> str:
    return "".join(str(text).split()).replace("**", "^").lower()


def are_equivalent(predicted: str | None, expected: str | None, tol: float = _NUMERIC_TOLERANCE) -> bool:
    """Return True when two answers are mathematically equivalent."""
    if predicted is None or expected is None:
        return False
    pred = str(predicted).strip()
    exp = str(expected).strip()
    if not pred or not exp:
        return False
    if _normalise(pred) == _normalise(exp):
        return True

    pred_expr = parse_expr_or_none(pred)
    exp_expr = parse_expr_or_none(exp)
    if pred_expr is None or exp_expr is None:
        return False

    try:
        if pred_expr.is_number and exp_expr.is_number:
            return abs(float(pred_expr) - float(exp_expr)) <= tol
    except (TypeError, ValueError):
        pass

    try:
        return simplify(pred_expr - exp_expr) == 0
    except Exception:
        return False


def check_answer(raw_output: str | None, expected: str) -> tuple[bool, str | None]:
    """Extract the answer from ``raw_output`` and check it.

    Returns ``(correct, extracted_answer)``; ``extracted_answer`` is
    ``None`` when no answer could be extracted.
    """
    from .extractor import extract_answer

    extracted = extract_answer(raw_output)
    if extracted is None:
        return False, None
    return are_equivalent(extracted, expected), extracted
