"""Run an evaluation: ask a model every task, score every answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .dataset import Task
from .scorers import EvalResult, score_one


class ModelAdapter(Protocol):
    name: str

    def generate(self, problem: str) -> str: ...


def run_evaluation(tasks: list[Task], model: ModelAdapter) -> list[EvalResult]:
    """Run ``model`` on every task and return the scored results."""
    return [score_one(task, model.generate(task.problem)) for task in tasks]


def save_results(results: list[EvalResult], path: str | Path) -> Path:
    """Write results as JSON (one object with a ``results`` list)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"results": [r.to_dict() for r in results]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_results(path: str | Path) -> list[EvalResult]:
    """Read results previously written by :func:`save_results`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"results file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalResult.from_dict(item) for item in data["results"]]
