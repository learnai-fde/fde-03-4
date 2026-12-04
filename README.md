# fde-03-4: Loop Budgets, Checkpoints & Graceful Failure

Reference implementation for **FDE Module 03.4 (Loop Budgets, Checkpoints & Graceful Failure)**.

## What This Covers

- **Multi-dimensional loop budgets:** Enforces `max_steps`, `max_total_tokens`, and `max_elapsed_ms` ceilings before every step.
- **Deterministic cycle detection:** Detects repeated identical `(tool_name, arguments)` calls and halts immediately rather than burning remaining budget.
- **Context compaction & graceful fallback:** Compacts older step observations when context exceeds `max_context_chars` while retaining the goal and recent steps, and returns structured partial diagnostics on early termination or tool errors.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
