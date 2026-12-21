"""Summarise results into a dict and a human-readable text report."""

from __future__ import annotations

from .scorers import EvalResult, aggregate


def summarize(results: list[EvalResult]) -> dict:
    """Return the aggregate summary dict (see :func:`scorers.aggregate`)."""
    return aggregate(results)


def format_report(
    results: list[EvalResult], max_failures: int = 5
) -> str:
    """Render a plain-text report for ``results``."""
    summary = aggregate(results)
    lines = [
        "LLM Eval Kit — report",
        f"Tasks:    {summary['total']}",
        f"Correct:  {summary['correct']}",
        f"Accuracy: {summary['accuracy']:.1%}",
        f"Pass@1:   {summary['pass_at_1']:.1%}",
        "",
        "By category:",
    ]
    for category, bucket in summary["by_category"].items():
        lines.append(
            f"  {category:<15} {bucket['correct']:>2}/{bucket['total']:<2} "
            f"({bucket['accuracy']:.1%})"
        )
    failures = [r for r in results if not r.correct]
    if failures:
        lines.append("")
        lines.append(f"Failures ({len(failures)}), showing up to {max_failures}:")
        for failure in failures[:max_failures]:
            lines.append(f"  - [{failure.task_id}] {failure.problem}")
            lines.append(f"    expected: {failure.ground_truth}")
            lines.append(f"    got:      {failure.extracted!r} (raw: {failure.raw_output[:80]!r})")
    else:
        lines.append("")
        lines.append("No failures.")
    return "\n".join(lines) + "\n"
