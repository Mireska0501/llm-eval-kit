"""LLM Eval Kit — a small, offline evaluation harness for math answers.

Evaluates free-text model outputs against SymPy ground truth.
No API key is required to run the built-in dummy and SymPy-baseline
models; a real model adapter is optional (see models.OpenAICompatibleAdapter).
"""

__version__ = "0.1.0"

from .checker import are_equivalent, check_answer
from .dataset import Task, load_tasks
from .extractor import extract_answer
from .models import DummyModel, OpenAICompatibleAdapter, SympyBaselineModel
from .report import format_report, summarize
from .runner import run_evaluation
from .scorers import EvalResult, score_one

__all__ = [
    "__version__",
    "Task",
    "EvalResult",
    "are_equivalent",
    "check_answer",
    "extract_answer",
    "load_tasks",
    "run_evaluation",
    "score_one",
    "summarize",
    "format_report",
    "DummyModel",
    "SympyBaselineModel",
    "OpenAICompatibleAdapter",
]
