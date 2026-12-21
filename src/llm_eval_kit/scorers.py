"""Scoring: one result per task, plus aggregation.

Scoring is deliberately simple and auditable:

* **exact** — the extracted answer is string-identical to the ground
  truth after whitespace normalisation.
* **symbolic** — SymPy proves the two expressions are equal
  (factored vs expanded, ``2x`` vs ``2*x``, ...).
* **numeric** — both sides are numbers within 1e-6.
* **none** — no answer could be extracted, or it did not match.

There is no partial credit: a task is correct (1) or not (0).
``pass@1`` for a single-sample run is therefore the same as accuracy;
the name is kept because it is the standard term in eval harnesses.
"""

from __future__ import annotations

from dataclasses import dataclass

from .checker import are_equivalent, parse_expr_or_none
from .dataset import Task
from .extractor import extract_answer


@dataclass(frozen=True)
class EvalResult:
    """The scored outcome for one task."""

    task_id: str
    category: str
    problem: str
    ground_truth: str
    raw_output: str
    extracted: str | None
    correct: bool
    method: str  # "exact" | "symbolic" | "numeric" | "none"

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "problem": self.problem,
            "ground_truth": self.ground_truth,
            "raw_output": self.raw_output,
            "extracted": self.extracted,
            "correct": self.correct,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalResult":
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            problem=data["problem"],
            ground_truth=data["ground_truth"],
            raw_output=data["raw_output"],
            extracted=data.get("extracted"),
            correct=bool(data["correct"]),
            method=data.get("method", "none"),
        )


def _method_for(extracted: str | None, ground_truth: str, correct: bool) -> str:
    if extracted is None or not correct:
        return "none"
    if "".join(extracted.split()) == "".join(ground_truth.split()):
        return "exact"
    pred_expr = parse_expr_or_none(extracted)
    exp_expr = parse_expr_or_none(ground_truth)
    if pred_expr is not None and exp_expr is not None:
        try:
            if pred_expr.is_number and exp_expr.is_number:
                return "numeric"
        except (TypeError, ValueError):
            pass
        return "symbolic"
    return "exact"


def score_one(task: Task, raw_output: str | None) -> EvalResult:
    """Score one model output against one task."""
    extracted = extract_answer(raw_output)
    correct = bool(extracted) and are_equivalent(extracted, task.ground_truth)
    return EvalResult(
        task_id=task.id,
        category=task.category,
        problem=task.problem,
        ground_truth=task.ground_truth,
        raw_output=raw_output or "",
        extracted=extracted,
        correct=correct,
        method=_method_for(extracted, task.ground_truth, correct),
    )


def aggregate(results: list[EvalResult]) -> dict:
    """Aggregate results into overall and per-category accuracy."""
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    by_category: dict[str, dict] = {}
    for result in results:
        bucket = by_category.setdefault(
            result.category, {"total": 0, "correct": 0}
        )
        bucket["total"] += 1
        bucket["correct"] += 1 if result.correct else 0
    for bucket in by_category.values():
        bucket["accuracy"] = bucket["correct"] / bucket["total"] if bucket["total"] else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "pass_at_1": correct / total if total else 0.0,
        "by_category": dict(sorted(by_category.items())),
    }
