"""Command-line interface.

Usage::

    python -m llm_eval_kit run --dataset data/sample_tasks.jsonl \\
        --model sympy --output results.json
    python -m llm_eval_kit report results.json
"""

from __future__ import annotations

import argparse
import sys

from .dataset import load_tasks
from .models import DummyModel, OpenAICompatibleAdapter, SympyBaselineModel
from .report import format_report
from .runner import load_results, run_evaluation, save_results

MODELS = {
    "dummy": DummyModel,
    "sympy": SympyBaselineModel,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval-kit",
        description="Evaluate LLM math answers against SymPy ground truth.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a model over a dataset.")
    run.add_argument("--dataset", required=True, help="Path to a JSONL dataset.")
    run.add_argument(
        "--model",
        required=True,
        choices=["dummy", "sympy", "openai"],
        help="Model adapter: dummy (smoke test), sympy (offline baseline), "
        "openai (needs OPENAI_API_KEY).",
    )
    run.add_argument(
        "--model-name",
        default="gpt-4o-mini",
        help="Model name for --model openai (default: gpt-4o-mini).",
    )
    run.add_argument("--output", required=True, help="Where to write results JSON.")

    report = sub.add_parser("report", help="Print a report for a results file.")
    report.add_argument("results", help="Results JSON written by `run`.")
    report.add_argument(
        "--failures",
        type=int,
        default=5,
        help="How many failure examples to show (default: 5).",
    )
    return parser


def _make_model(args) -> object:
    if args.model == "openai":
        return OpenAICompatibleAdapter(model=args.model_name)
    return MODELS[args.model]()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        tasks = load_tasks(args.dataset)
        model = _make_model(args)
        results = run_evaluation(tasks, model)
        save_results(results, args.output)
        print(format_report(results))
        print(f"Results written to {args.output}")
        return 0
    if args.command == "report":
        results = load_results(args.results)
        print(format_report(results, max_failures=args.failures))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
