from pathlib import Path

import pytest

from llm_eval_kit.dataset import Task, load_tasks
from llm_eval_kit.scorers import aggregate, score_one

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_tasks.jsonl"


def test_load_sample_dataset():
    tasks = load_tasks(DATA)
    assert len(tasks) == 26
    assert {t.category for t in tasks} == {
        "factorization", "linear", "quadratic", "simplification", "expansion",
    }


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_tasks("no-such-file.jsonl")


def test_load_duplicate_id_raises(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"id": "a", "problem": "p", "ground_truth": "1", "category": "c"}\n'
        '{"id": "a", "problem": "p", "ground_truth": "1", "category": "c"}\n'
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(bad)


def test_load_missing_field_raises(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "problem": "p", "category": "c"}\n')
    with pytest.raises(ValueError, match="ground_truth"):
        load_tasks(bad)


def test_score_one_correct_and_wrong():
    task = Task(id="t1", problem="Factor: x**2 + 5*x + 6",
                ground_truth="(x + 2)*(x + 3)", category="factorization")
    assert score_one(task, "\\boxed{x^2 + 5x + 6}").correct
    assert score_one(task, "\\boxed{42}").correct is False


def test_aggregate_by_category():
    task = Task(id="t1", problem="p", ground_truth="2", category="linear")
    results = [score_one(task, "\\boxed{2}"), score_one(task, "\\boxed{3}")]
    summary = aggregate(results)
    assert summary["total"] == 2 and summary["correct"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["by_category"]["linear"]["accuracy"] == 0.5
