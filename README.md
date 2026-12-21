# LLM Eval Kit

A small, honest evaluation harness for maths answers from language
models. It asks a model each task in a dataset, extracts its final
answer, and checks it against SymPy ground truth — so a factored
answer scores the same as the expanded form, and a numerically-close
answer scores the same as the exact one.

Built as a portfolio project for an AI Evaluator / SME Task Creator:
the same skills used to design evaluation tasks (clear ground truth,
unambiguous scoring, failure analysis) applied to the harness itself.

## What it measures

- **Accuracy / pass@1** — fraction of tasks answered correctly on a
  single attempt (one sample per task, so pass@1 = accuracy here).
- **Accuracy by category** — factorization, linear equations,
  quadratics, simplification, expansion.
- **Failure examples** — the tasks a model got wrong, with the
  expected answer and what it actually produced.

## How scoring works

1. **Extract** — the final answer is taken from `\boxed{...}` if
   present (last one wins), otherwise from a `Final answer:` /
   `Answer:` marker, otherwise from the last answer-like line.
   Basic LaTeX (`\frac`, `\cdot`, `^`) is normalised first.
2. **Check** — SymPy proves equivalence: the difference of the two
   expressions must simplify to zero. Numbers compare within 1e-6.
   Unparseable answers score 0; the checker never raises.
3. **Score** — binary per task (1 correct / 0 wrong). No partial
   credit, no LLM-as-judge, so results are reproducible.

## Quick start (offline demo, no API key)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .   # installs the package from src/ in editable mode

# SymPy baseline solver — a symbolic reference, not an LLM.
# It should score 100%: if it doesn't, the checker is broken.
python -m llm_eval_kit run --dataset data/sample_tasks.jsonl \
    --model sympy --output results.json

# Smoke test — the dummy model always answers 1, so it scores 0%.
python -m llm_eval_kit run --dataset data/sample_tasks.jsonl \
    --model dummy --output results-dummy.json

# Report from a saved results file
python -m llm_eval_kit report results.json
```

Run the tests:

```bash
pytest
```

## Example report output

```
LLM Eval Kit — report
Tasks:    26
Correct:  26
Accuracy: 100.0%
Pass@1:   100.0%

By category:
  expansion       5/5  (100.0%)
  factorization   6/6  (100.0%)
  linear          5/5  (100.0%)
  quadratic       5/5  (100.0%)
  simplification  5/5  (100.0%)

No failures.
```

With `--model dummy` the same report shows `Accuracy: 0.0%` and
lists the failures — that is the point of the dummy: it proves the
harness can tell a good answer from a bad one.

## Dataset

`data/sample_tasks.jsonl` — 26 tasks, one JSON object per line:

```json
{"id": "fac-01", "problem": "Factor: x**2 + 5*x + 6",
 "ground_truth": "(x + 2)*(x + 3)", "category": "factorization"}
```

Ground truths were computed with SymPy (`factor` / `solve` /
`simplify` / `expand`), not hand-typed. Add your own tasks in the
same format; `load_tasks` validates ids, fields, and duplicates.

## Plug in a real model

Implement the one-method adapter interface, or use the built-in
OpenAI-compatible adapter:

```python
from llm_eval_kit.models import OpenAICompatibleAdapter

model = OpenAICompatibleAdapter(model="gpt-4o-mini")  # reads OPENAI_API_KEY
```

```bash
export OPENAI_API_KEY="..."   # never hard-code a key, never commit one
python -m llm_eval_kit run --dataset data/sample_tasks.jsonl \
    --model openai --model-name gpt-4o-mini --output results.json
```

Any class with `.name` and `.generate(problem: str) -> str` works —
pass it to `run_evaluation(tasks, model)` in Python.

## Project layout

```
src/llm_eval_kit/
  dataset.py    JSONL loading + validation
  extractor.py  final-answer extraction from free text
  checker.py    SymPy equivalence checking
  scorers.py    per-task scoring + aggregation
  models.py     dummy, SymPy baseline, OpenAI-compatible adapters
  runner.py     run evaluation, save/load results JSON
  report.py     summary dict + plain-text report
  cli.py        `run` and `report` subcommands
data/sample_tasks.jsonl   26 SymPy-verified tasks
tests/                    27 tests (checker, extractor, scoring, e2e)
```

## Limitations

- **Maths only, small sample** — 26 tasks across 5 categories.
  A 100% here means "correct on these 26", not "good at maths".
  Add more tasks before drawing conclusions about a real model.
- **Final-answer scoring** — working / reasoning steps are not
  scored, only the extracted final answer.
- **Single sample** — pass@1 only; no pass@k, no temperature sweep.
- **One variable** — expressions use `x` (plus `y`, `z` in the
  checker); multi-variable or word problems are out of scope.

## Tech stack

Python 3.10+, SymPy, pytest. Standard library only for the optional
OpenAI-compatible adapter (no extra HTTP dependency).
