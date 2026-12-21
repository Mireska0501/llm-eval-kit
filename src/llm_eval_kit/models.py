"""Model adapters.

Every adapter implements ``generate(problem) -> str`` and returns
free text, as a real LLM would. The harness extracts the final
answer from that text, so adapters do not need to return bare values.

Built-in adapters (no API key, fully offline):

* :class:`DummyModel` — always answers ``\\boxed{1}``. A smoke test
  that proves the harness runs end to end; it is not a real model
  and is expected to score near zero.
* :class:`SympyBaselineModel` — a symbolic reference solver. It
  parses the problem, solves it with SymPy, and answers in the same
  ``\\boxed{...}`` format. Labelled a baseline, not an LLM: it shows
  what a correct answer looks like and validates the checker — if
  the baseline scores badly, the checker (not the model) is broken.

Optional adapter:

* :class:`OpenAICompatibleAdapter` — talks to any OpenAI-compatible
  ``/v1/chat/completions`` endpoint. The API key comes only from the
  ``OPENAI_API_KEY`` environment variable (or an explicit argument);
  it is never hard-coded, never logged, and never called by the
  tests or the offline demo.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from sympy import Symbol, expand, factor, simplify, solve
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
_X = Symbol("x")

_EXPR_RE = re.compile(r"([0-9a-zA-Z\.\+\-\*/\^\(\) ]+)")


def _parse_math(text: str):
    """Parse a math expression from problem text, or return None."""
    text = text.replace("**", "^")
    try:
        return parse_expr(
            text,
            local_dict={"x": _X},
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except Exception:
        return None


@dataclass
class DummyModel:
    """Smoke-test adapter: always answers ``\\boxed{1}``."""

    name: str = "dummy"

    def generate(self, problem: str) -> str:
        return "The answer is \\boxed{1}"


@dataclass
class SympyBaselineModel:
    """Offline symbolic baseline solver (not an LLM).

    Understands the problem formats used in ``data/sample_tasks.jsonl``:
    ``Factor: <expr>``, ``Expand: <expr>``, ``Simplify: <expr>`` and
    ``Solve for x: <equation>`` (optionally asking for the larger /
    smaller / positive root).
    """

    name: str = "sympy-baseline"

    def generate(self, problem: str) -> str:
        result = self._solve(problem)
        if result is None:
            return "I don't know."
        return f"The answer is \\boxed{{{result}}}"

    def _solve(self, problem: str):
        text = problem.strip()
        lower = text.lower()
        # The expression is everything after the first colon.
        expr_text = text.split(":", 1)[-1].strip() if ":" in text else text

        if "solve" in lower and "=" in expr_text:
            # Extract just the equation, ignoring a trailing clause
            # such as ", give the larger root".
            eq_match = re.search(
                r"([0-9a-zA-Z\.\+\-\*/\^\(\) ]+?)\s*=\s*([0-9a-zA-Z\.\+\-\*/\^\(\) ]+)",
                expr_text,
            )
            if eq_match is None:
                return None
            lhs_text, rhs_text = eq_match.group(1), eq_match.group(2)
            lhs = _parse_math(lhs_text)
            rhs = _parse_math(rhs_text)
            if lhs is None or rhs is None:
                return None
            solutions = solve(lhs - rhs, _X)
            if not solutions:
                return None
            numeric = [s for s in solutions if s.is_number]
            if "larger" in lower and numeric:
                return max(numeric, key=float)
            if "smaller" in lower and numeric:
                return min(numeric, key=float)
            if "positive" in lower and numeric:
                positives = [s for s in numeric if float(s) > 0]
                if positives:
                    return positives[0]
            return solutions[0]

        expr = _parse_math(expr_text)
        if expr is None:
            return None
        if "factor" in lower:
            return factor(expr)
        if "expand" in lower:
            return expand(expr)
        # Simplify / evaluate / anything else: simplify.
        return simplify(expr)


class OpenAICompatibleAdapter:
    """Optional adapter for an OpenAI-compatible chat API.

    Requires ``OPENAI_API_KEY`` in the environment (or ``api_key``
    passed explicitly). Uses only the standard library. Raises
    ``RuntimeError`` without a key, so a missing key fails loudly
    instead of silently producing fake results.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        name: str | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.name = name or f"openai-compatible:{model}"
        if not self.api_key:
            raise RuntimeError(
                "OpenAICompatibleAdapter needs an API key: set "
                "OPENAI_API_KEY in the environment."
            )

    def generate(self, problem: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Solve this maths problem. Put your final "
                            f"answer in \\boxed{{...}}.\n\n{problem}"
                        ),
                    }
                ],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
