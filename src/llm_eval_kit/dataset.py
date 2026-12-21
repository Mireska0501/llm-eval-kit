"""Task dataset format and loader.

JSONL, one task per line:
  {"id": "fac-01", "problem": "Factor: x**2 + 5*x + 6",
   "ground_truth": "(x + 2)*(x + 3)", "category": "factorization"}

``ground_truth`` is the expected final answer as a SymPy-parseable
expression or number. For equations it is the requested solution
value (e.g. "2" for "Solve for x: 2*x + 3 = 7").
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = ("id", "problem", "ground_truth", "category")


@dataclass(frozen=True)
class Task:
    id: str
    problem: str
    ground_truth: str
    category: str

    def to_dict(self) -> dict:
        return {"id": self.id, "problem": self.problem,
                "ground_truth": self.ground_truth, "category": self.category}


def load_tasks(path: str | Path) -> list[Task]:
    """Load and validate tasks from a JSONL file.

    Raises FileNotFoundError if missing, ValueError on bad JSON,
    missing/empty fields, or duplicate ids.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    tasks: list[Task] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{path}:{lineno}: task must be a JSON object")
            for field in REQUIRED_FIELDS:
                if field not in raw or not str(raw[field]).strip():
                    raise ValueError(f"{path}:{lineno}: missing/empty field {field!r}")
            if raw["id"] in seen_ids:
                raise ValueError(f"{path}:{lineno}: duplicate id {raw['id']!r}")
            seen_ids.add(raw["id"])
            tasks.append(Task(id=raw["id"], problem=raw["problem"],
                              ground_truth=raw["ground_truth"], category=raw["category"]))
    if not tasks:
        raise ValueError(f"{path}: dataset is empty")
    return tasks
