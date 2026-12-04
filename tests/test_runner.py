"""Tests for bounded agent loops, cycle detection, compaction, and graceful fallback."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fde_03_4.schemas import LoopBudget, PlannedStep, ToolStepRecord
from fde_03_4.runner import run_bounded_agent_loop


def test_completes_within_budget_and_records_checkpoints() -> None:
    persisted: list[ToolStepRecord] = []

    def planner(goal: str, context: str, history: list[ToolStepRecord]) -> PlannedStep:
        if len(history) == 0:
            return PlannedStep(tool_name="lookup_shipment", arguments={"id": "SHP-10"}, estimated_tokens=150)
        return PlannedStep(done=True, final_answer="Shipment SHP-10 is cleared at port.", estimated_tokens=120)

    def executor(tool_name: str, args: dict[str, object]) -> str:
        return f"status=CLEARED for {args['id']}"

    result = run_bounded_agent_loop(
        goal="Check shipment SHP-10 status",
        planner=planner,
        tool_executor=executor,
        budget=LoopBudget(max_steps=4, max_total_tokens=1000),
        checkpoint_sink=persisted.append,
    )

    assert result.status == "completed"
    assert result.termination_reason == "completed"
    assert result.steps_executed == 1
    assert len(persisted) == 1
    assert "CLEARED" in result.summary


def test_stops_gracefully_on_max_steps_exceeded() -> None:
    def planner(goal: str, context: str, history: list[ToolStepRecord]) -> PlannedStep:
        step_idx = len(history) + 1
        return PlannedStep(tool_name="fetch_page", arguments={"page": step_idx}, estimated_tokens=100)

    result = run_bounded_agent_loop(
        goal="Scan shipment manifests",
        planner=planner,
        tool_executor=lambda tool, args: f"page_{args['page']}_ok",
        budget=LoopBudget(max_steps=2, max_total_tokens=5000),
    )

    assert result.status == "stopped_gracefully"
    assert result.termination_reason == "max_steps_exceeded"
    assert result.steps_executed == 2
    assert "Partial findings" in result.summary


def test_detects_repeated_tool_call_cycle_immediately() -> None:
    def planner(goal: str, context: str, history: list[ToolStepRecord]) -> PlannedStep:
        return PlannedStep(tool_name="query_carrier", arguments={"shipment": "SHP-99"}, estimated_tokens=100)

    result = run_bounded_agent_loop(
        goal="Resolve carrier hold",
        planner=planner,
        tool_executor=lambda tool, args: "pending_retry",
        budget=LoopBudget(max_steps=6, max_total_tokens=5000),
    )

    assert result.status == "stopped_gracefully"
    assert result.termination_reason == "cycle_detected"
    assert result.steps_executed == 1


def test_compacts_context_when_observations_exceed_threshold() -> None:
    def planner(goal: str, context: str, history: list[ToolStepRecord]) -> PlannedStep:
        if len(history) < 4:
            return PlannedStep(
                tool_name="read_manifest",
                arguments={"chunk": len(history) + 1},
                estimated_tokens=80,
            )
        return PlannedStep(done=True, final_answer="All 4 chunks reviewed.", estimated_tokens=80)

    result = run_bounded_agent_loop(
        goal="Audit long freight manifest",
        planner=planner,
        tool_executor=lambda tool, args: "X" * 120,
        budget=LoopBudget(max_steps=6, max_total_tokens=5000, max_context_chars=260, keep_recent_steps=1),
    )

    assert result.status == "completed"
    assert result.compaction_count >= 1
    assert len(result.compacted_context) <= 260
    assert "Goal: Audit long freight manifest" in result.compacted_context


def test_tool_failure_returns_graceful_fallback_diagnostics() -> None:
    def planner(goal: str, context: str, history: list[ToolStepRecord]) -> PlannedStep:
        if len(history) == 0:
            return PlannedStep(tool_name="get_invoice", arguments={"inv": "INV-1"}, estimated_tokens=100)
        return PlannedStep(tool_name="post_adjustment", arguments={"inv": "INV-1"}, estimated_tokens=100)

    def executor(tool_name: str, args: dict[str, object]) -> str:
        if tool_name == "post_adjustment":
            raise RuntimeError("ERP gateway 503 unavailable")
        return "invoice_verified"

    result = run_bounded_agent_loop(
        goal="Apply verified freight adjustment",
        planner=planner,
        tool_executor=executor,
        budget=LoopBudget(max_steps=5, max_total_tokens=2000),
    )

    assert result.status == "stopped_gracefully"
    assert result.termination_reason == "tool_execution_error"
    assert result.steps_executed == 1
    assert "ERP gateway 503 unavailable" in (result.diagnostic_detail or "")
    assert "invoice_verified" in result.summary


def test_rejects_boolean_budget_fields() -> None:
    with pytest.raises(ValidationError):
        LoopBudget(max_steps=True)  # type: ignore[arg-type]
