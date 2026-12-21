from pathlib import Path

import pytest

from llm_eval_kit.cli import main
from llm_eval_kit.dataset import load_tasks
from llm_eval_kit.models import DummyModel, OpenAICompatibleAdapter, SympyBaselineModel
from llm_eval_kit.report import format_report
from llm_eval_kit.runner import load_results, run_evaluation, save_results

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_tasks.jsonl"


def test_sympy_baseline_scores_high():
    tasks = load_tasks(DATA)
    results = run_evaluation(tasks, SympyBaselineModel())
    accuracy = sum(r.correct for r in results) / len(results)
    assert accuracy == 1.0, [r for r in results if not r.correct]


def test_dummy_model_scores_low():
    tasks = load_tasks(DATA)
    results = run_evaluation(tasks, DummyModel())
    assert sum(r.correct for r in results) == 0


def test_openai_adapter_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="API key"):
        OpenAICompatibleAdapter()


def test_save_and_load_results_roundtrip(tmp_path):
    tasks = load_tasks(DATA)[:3]
    results = run_evaluation(tasks, SympyBaselineModel())
    path = tmp_path / "results.json"
    save_results(results, path)
    loaded = load_results(path)
    assert len(loaded) == 3 and all(r.correct for r in loaded)


def test_cli_run_and_report(tmp_path, capsys):
    out = tmp_path / "results.json"
    assert main(["run", "--dataset", str(DATA), "--model", "sympy",
                 "--output", str(out)]) == 0
    assert out.is_file()
    assert main(["report", str(out)]) == 0
    assert "Accuracy: 100.0%" in capsys.readouterr().out


def test_report_shows_failures():
    tasks = load_tasks(DATA)[:2]
    results = run_evaluation(tasks, DummyModel())
    report = format_report(results)
    assert "Accuracy: 0.0%" in report
    assert "Failures (2)" in report
