# fde-03-4: Loop Budgets, Checkpoints & Graceful Failure

Reference implementation for **FDE Module 03.4 (Loop Budgets, Checkpoints & Graceful Failure)**.

## What This Covers

- **Multi-dimensional loop budgets:** Enforces `max_steps`, planner-estimated `max_total_tokens`, and cooperative `max_elapsed_ms` ceilings.
- **Strict argument validation & cycle detection:** Rejects circular, deeply nested, or non-JSON arguments and halts immediately on repeated `(tool_name, arguments)` calls.
- **Context compaction, observation caps & graceful fallback:** Compacts older steps while preserving the goal and recent observations, caps retained observation size with `max_observation_chars`, and returns structured diagnostics on early termination or failures.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
