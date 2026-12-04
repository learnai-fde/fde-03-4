"""Tests for bounded agent loops, cycle detection, compaction, and graceful fallback."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fde_03_4.schemas import LoopBudget, PlannedStep, ToolStepRecord
from fde_03_4.runner import compact_context_history, run_bounded_agent_loop


def test_completes_within_budget_and_records_checkpoints() -> None:
    persisted: list[ToolStepRecord] = []

    def planner(goal: str, context: str, steps_executed: int) -> PlannedStep:
        if steps_executed == 0:
            return PlannedStep(tool_name="lookup_shipment", arguments={"id": "SHP-10"}, estimated_tokens=150)
        return PlannedStep(done=True, final_answer="Shipment SHP-10 is cleared at port.", estimated_tokens=120)

    result = run_bounded_agent_loop(
        goal="Check shipment SHP-10 status",
        planner=planner,
        tool_executor=lambda tool, args: f"status=CLEARED for {args['id']}",
        budget=LoopBudget(max_steps=4, max_total_tokens=1000),
        checkpoint_sink=persisted.append,
    )
    assert result.status == "completed"
    assert result.steps_executed == 1
    assert len(persisted) == 1
    assert result.total_tokens_used == 270


def test_stops_gracefully_on_max_steps_exceeded() -> None:
    def planner(goal: str, context: str, steps_executed: int) -> PlannedStep:
        return PlannedStep(tool_name="fetch_page", arguments={"page": steps_executed + 1}, estimated_tokens=100)

    result = run_bounded_agent_loop(
        "Scan shipment manifests", planner,
        lambda tool, args: f"page_{args['page']}_ok",
        LoopBudget(max_steps=2, max_total_tokens=5000),
    )
    assert result.termination_reason == "max_steps_exceeded"
    assert result.steps_executed == 2


def test_detects_repeated_tool_call_cycle_immediately() -> None:
    planner = lambda goal, context, steps_executed: PlannedStep(
        tool_name="query_carrier", arguments={"shipment": "SHP-99"}, estimated_tokens=100
    )
    result = run_bounded_agent_loop(
        "Resolve carrier hold", planner, lambda tool, args: "pending_retry",
        LoopBudget(max_steps=6, max_total_tokens=5000),
    )
    assert result.termination_reason == "cycle_detected"
    assert result.steps_executed == 1


def test_compacts_context_to_limit_and_preserves_goal_and_latest_observation() -> None:
    records = [
        ToolStepRecord(step_number=i, tool_name="read_manifest", arguments={"chunk": i},
                       observation=("old-" if i < 3 else "LATEST-") + "X" * 120, estimated_tokens=10)
        for i in range(1, 5)
    ]
    context, compacted = compact_context_history(
        "Audit long freight manifest", records, max_context_chars=150, keep_recent_steps=2
    )
    assert compacted is True
    assert len(context) <= 150
    assert "Goal: Audit long freight manifest" in context
    assert "LATEST-" in context


def test_goal_larger_than_context_budget_is_rejected() -> None:
    with pytest.raises(ValueError, match="goal itself exceeds"):
        compact_context_history("A very long goal", [], max_context_chars=5, keep_recent_steps=1)


def test_token_budget_is_checked_before_accepting_planner_completion() -> None:
    result = run_bounded_agent_loop(
        "Finish task",
        lambda goal, context, steps_executed: PlannedStep(
            done=True, final_answer="Done", estimated_tokens=100
        ),
        lambda tool, args: "unused",
        LoopBudget(max_total_tokens=100),
    )
    assert result.termination_reason == "token_budget_exceeded"
    assert result.status == "stopped_gracefully"


def test_timeout_is_checked_after_planner_returns() -> None:
    times = iter([0.0, 0.0, 150.0])
    result = run_bounded_agent_loop(
        "Slow planning",
        lambda goal, context, steps_executed: PlannedStep(
            done=True, final_answer="Done", estimated_tokens=10
        ),
        lambda tool, args: "unused",
        LoopBudget(max_elapsed_ms=100),
        clock_ms=lambda: next(times),
    )
    assert result.termination_reason == "timeout_exceeded"


def test_timeout_is_checked_after_tool_returns_and_checkpoint_is_kept() -> None:
    times = iter([0.0, 0.0, 0.0, 0.0, 150.0])
    result = run_bounded_agent_loop(
        "Slow tool",
        lambda goal, context, steps_executed: PlannedStep(
            tool_name="slow_lookup", arguments={}, estimated_tokens=10
        ),
        lambda tool, args: "tool completed",
        LoopBudget(max_elapsed_ms=100),
        clock_ms=lambda: next(times),
    )
    assert result.termination_reason == "timeout_exceeded"
    assert result.steps_executed == 1
    assert result.checkpoints[0].observation == "tool completed"


def test_checkpoint_sink_failure_returns_diagnostic() -> None:
    result = run_bounded_agent_loop(
        "Persist result",
        lambda goal, context, steps_executed: PlannedStep(
            tool_name="lookup", arguments={}, estimated_tokens=10
        ),
        lambda tool, args: "lookup completed",
        LoopBudget(),
        checkpoint_sink=lambda record: (_ for _ in ()).throw(OSError("disk full")),
    )
    assert result.termination_reason == "checkpoint_persistence_error"
    assert result.steps_executed == 1
    assert "reconcile before retrying" in (result.diagnostic_detail or "")


def test_planner_exception_returns_graceful_diagnostic() -> None:
    def planner(goal, context, history):
        raise RuntimeError("planner unavailable")

    result = run_bounded_agent_loop("Plan task", planner, lambda tool, args: "unused")
    assert result.termination_reason == "planner_error"
    assert "planner unavailable" in (result.diagnostic_detail or "")


def test_tool_failure_returns_graceful_fallback_diagnostics() -> None:
    def planner(goal: str, context: str, steps_executed: int) -> PlannedStep:
        if steps_executed == 0:
            return PlannedStep(tool_name="get_invoice", arguments={"inv": "INV-1"}, estimated_tokens=100)
        return PlannedStep(tool_name="post_adjustment", arguments={"inv": "INV-1"}, estimated_tokens=100)

    def executor(tool_name: str, args: dict[str, object]) -> str:
        if tool_name == "post_adjustment":
            raise RuntimeError("ERP gateway 503 unavailable")
        return "invoice_verified"

    result = run_bounded_agent_loop(
        "Apply verified freight adjustment", planner, executor,
        LoopBudget(max_steps=5, max_total_tokens=2000),
    )
    assert result.termination_reason == "tool_execution_error"
    assert result.steps_executed == 1
    assert "ERP gateway 503 unavailable" in (result.diagnostic_detail or "")
    assert "invoice_verified" in result.summary


def test_rejects_lossy_or_nonstandard_tool_arguments() -> None:
    from fde_03_4.runner import canonical_call_signature

    with pytest.raises(ValueError, match="non-string dictionary key"):
        canonical_call_signature("lookup", {1: "shipment"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-finite"):
        canonical_call_signature("lookup", {"amount": float("nan")})


def test_caps_retained_tool_observation_size() -> None:
    result = run_bounded_agent_loop(
        "Read a large manifest",
        lambda goal, context, steps: PlannedStep(
            tool_name="read_manifest", arguments={}, estimated_tokens=10
        ),
        lambda tool, args: "X" * 100,
        LoopBudget(max_observation_chars=20, max_context_chars=200),
    )
    assert result.steps_executed == 1
    assert len(result.checkpoints[0].observation) == 20
    assert result.checkpoints[0].observation.endswith("…")


def test_timeout_after_slow_checkpoint_sink_is_reported() -> None:
    times = iter([0.0, 0.0, 0.0, 0.0, 0.0, 150.0])
    persisted: list[ToolStepRecord] = []

    def slow_sink(record: ToolStepRecord) -> None:
        persisted.append(record)

    result = run_bounded_agent_loop(
        "Persist a slow checkpoint",
        lambda goal, context, steps: PlannedStep(
            tool_name="lookup", arguments={}, estimated_tokens=10
        ),
        lambda tool, args: "tool completed",
        LoopBudget(max_elapsed_ms=100),
        checkpoint_sink=slow_sink,
        clock_ms=lambda: next(times),
    )
    assert result.termination_reason == "timeout_exceeded"
    assert result.steps_executed == 1
    assert len(persisted) == 1


def test_tool_executor_mutation_does_not_change_checkpoint_arguments() -> None:
    def mutating_executor(tool: str, args: dict[str, object]) -> str:
        args["nested"]["id"] = "MUTATED"  # type: ignore[index]
        return "lookup complete"

    result = run_bounded_agent_loop(
        "Lookup shipment",
        lambda goal, context, steps: PlannedStep(
            tool_name="lookup", arguments={"nested": {"id": "SHP-10"}}, estimated_tokens=10
        ),
        mutating_executor,
        LoopBudget(),
    )
    assert result.checkpoints[0].arguments == {"nested": {"id": "SHP-10"}}


def test_rejects_boolean_budget_fields() -> None:
    with pytest.raises(ValidationError):
        LoopBudget(max_steps=True)  # type: ignore[arg-type]


def test_timeout_is_checked_immediately_before_tool_execution() -> None:
    calls: list[str] = []
    times = iter([0.0, 0.0, 0.0, 150.0])

    result = run_bounded_agent_loop(
        "Do not start a late tool call",
        lambda goal, context, steps: PlannedStep(
            tool_name="lookup", arguments={}, estimated_tokens=10
        ),
        lambda tool, args: calls.append(tool) or "unexpected",
        LoopBudget(max_elapsed_ms=100),
        clock_ms=lambda: next(times),
    )

    assert result.termination_reason == "timeout_exceeded"
    assert calls == []
    assert result.steps_executed == 0


def test_rejects_circular_and_excessively_nested_arguments() -> None:
    from fde_03_4.runner import canonical_call_signature

    circular: dict[str, object] = {}
    circular["self"] = circular
    with pytest.raises(ValueError, match="circular reference"):
        canonical_call_signature("lookup", circular)

    deeply_nested: object = "leaf"
    for _ in range(55):
        deeply_nested = [deeply_nested]
    with pytest.raises(ValueError, match="maximum supported nesting depth"):
        canonical_call_signature("lookup", {"nested": deeply_nested})


def test_planned_step_rejects_conflicting_action_fields() -> None:
    with pytest.raises(ValidationError, match="done=True cannot include"):
        PlannedStep(
            done=True, final_answer="Finished",
            tool_name="lookup", arguments={"id": "SHP-1"},
        )

    with pytest.raises(ValidationError, match="done=False cannot include"):
        PlannedStep(done=False, final_answer="Finished", tool_name="lookup")

    with pytest.raises(ValidationError, match="requires a non-blank final_answer"):
        PlannedStep(done=True, final_answer="   ")


def test_planner_exception_after_deadline_is_reported_as_timeout() -> None:
    times = iter([0.0, 0.0, 150.0])

    def slow_failing_planner(goal, context, steps_executed):
        raise RuntimeError("planner timed out upstream")

    result = run_bounded_agent_loop(
        "Slow failing plan",
        slow_failing_planner,
        lambda tool, args: "unused",
        LoopBudget(max_elapsed_ms=100),
        clock_ms=lambda: next(times),
    )
    assert result.termination_reason == "timeout_exceeded"
    assert "planner timed out upstream" in (result.diagnostic_detail or "")
    assert result.steps_executed == 0


def test_tool_exception_after_deadline_is_timeout_and_keeps_prior_checkpoints() -> None:
    ticks = iter([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 150.0])
    calls = 0

    def planner(goal, context, steps_executed):
        nonlocal calls
        calls += 1
        if calls == 1:
            return PlannedStep(tool_name="first_lookup", arguments={"id": "A"}, estimated_tokens=5)
        return PlannedStep(tool_name="second_lookup", arguments={"id": "B"}, estimated_tokens=5)

    def executor(tool, args):
        if tool == "first_lookup":
            return "first checkpoint saved"
        raise RuntimeError("remote tool failed after request")

    result = run_bounded_agent_loop(
        "Run two lookups",
        planner,
        executor,
        LoopBudget(max_elapsed_ms=100),
        clock_ms=lambda: next(ticks),
    )
    assert result.termination_reason == "timeout_exceeded"
    assert result.steps_executed == 1
    assert result.checkpoints[0].observation == "first checkpoint saved"
    assert "reconcile" in (result.diagnostic_detail or "").lower()
