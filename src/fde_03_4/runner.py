"""Bounded multi-step runner with cycle detection, context compaction, and graceful fallback."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from fde_03_4.schemas import (
    BoundedLoopResult,
    LoopBudget,
    PlannedStep,
    ToolStepRecord,
    TerminationReason,
    _require_non_blank,
)

PlannerFn = Callable[[str, str, list[ToolStepRecord]], PlannedStep]
ToolExecutorFn = Callable[[str, dict[str, Any]], str]
ClockMsFn = Callable[[], float]


def canonical_call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Build a deterministic signature for cycle detection across tool calls."""
    clean_tool = _require_non_blank(tool_name, "tool_name")
    normalized_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return f"{clean_tool}:{normalized_args}"


def detect_cycle(
    seen_signatures: set[str],
    tool_name: str,
    arguments: dict[str, Any],
) -> bool:
    """Return True if the exact (tool_name, arguments) call was already executed."""
    return canonical_call_signature(tool_name, arguments) in seen_signatures


def compact_context_history(
    goal: str,
    checkpoints: list[ToolStepRecord],
    max_context_chars: int,
    keep_recent_steps: int,
) -> tuple[str, bool]:
    """Compact older step observations while preserving the goal and recent steps."""
    clean_goal = _require_non_blank(goal, "goal")
    full_lines = [f"Goal: {clean_goal}"] + [
        f"Step {rec.step_number} [{rec.tool_name}]: {rec.observation}"
        for rec in checkpoints
    ]
    full_text = "\n".join(full_lines)
    if len(full_text) <= max_context_chars or len(checkpoints) <= keep_recent_steps:
        return full_text, False

    older = checkpoints[:-keep_recent_steps]
    recent = checkpoints[-keep_recent_steps:]
    digest_items = [
        f"S{rec.step_number}:{rec.tool_name}={rec.observation[:60].strip()}"
        for rec in older
    ]
    digest = "Compacted earlier steps: " + "; ".join(digest_items)
    recent_lines = [
        f"Step {rec.step_number} [{rec.tool_name}]: {rec.observation}"
        for rec in recent
    ]
    compacted = "\n".join([f"Goal: {clean_goal}", digest, *recent_lines])
    if len(compacted) > max_context_chars:
        compacted = compacted[:max_context_chars].rstrip()
    return compacted, True


def _build_graceful_fallback(
    goal: str,
    reason: TerminationReason,
    detail: str,
    checkpoints: list[ToolStepRecord],
    total_tokens: int,
    compaction_count: int,
    compacted_context: str,
) -> BoundedLoopResult:
    if checkpoints:
        findings = "; ".join(
            f"step {c.step_number} ({c.tool_name}): {c.observation[:80]}"
            for c in checkpoints
        )
        summary = (
            f"Stopped gracefully ({reason}) for '{goal}'. "
            f"Partial findings from {len(checkpoints)} completed step(s): {findings}."
        )
    else:
        summary = (
            f"Stopped gracefully ({reason}) for '{goal}' before completing any tool steps."
        )
    return BoundedLoopResult(
        status="stopped_gracefully",
        termination_reason=reason,
        summary=summary,
        steps_executed=len(checkpoints),
        total_tokens_used=total_tokens,
        compaction_count=compaction_count,
        checkpoints=list(checkpoints),
        compacted_context=compacted_context,
        diagnostic_detail=detail,
    )


def run_bounded_agent_loop(
    goal: str,
    planner: PlannerFn,
    tool_executor: ToolExecutorFn,
    budget: LoopBudget | None = None,
    checkpoint_sink: Callable[[ToolStepRecord], None] | None = None,
    clock_ms: ClockMsFn | None = None,
) -> BoundedLoopResult:
    """Execute a multi-step agent loop bounded by step, token, time, and cycle limits."""
    clean_goal = _require_non_blank(goal, "goal")
    active_budget = budget or LoopBudget()
    now_ms: ClockMsFn = clock_ms or (lambda: time.monotonic() * 1000.0)
    start_ms = now_ms()

    checkpoints: list[ToolStepRecord] = []
    seen_signatures: set[str] = set()
    total_tokens = 0
    compaction_count = 0
    context_text = f"Goal: {clean_goal}"

    while True:
        elapsed_ms = now_ms() - start_ms
        if elapsed_ms >= active_budget.max_elapsed_ms:
            return _build_graceful_fallback(
                clean_goal,
                "timeout_exceeded",
                f"Elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        if total_tokens >= active_budget.max_total_tokens:
            return _build_graceful_fallback(
                clean_goal,
                "token_budget_exceeded",
                f"Total tokens {total_tokens} reached limit {active_budget.max_total_tokens}",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        plan = planner(clean_goal, context_text, list(checkpoints))
        total_tokens += plan.estimated_tokens

        if plan.done:
            final_text = (plan.final_answer or "").strip()
            if not final_text:
                return _build_graceful_fallback(
                    clean_goal,
                    "tool_execution_error",
                    "Planner marked run done without a non-blank final_answer",
                    checkpoints,
                    total_tokens,
                    compaction_count,
                    context_text,
                )
            return BoundedLoopResult(
                status="completed",
                termination_reason="completed",
                summary=final_text,
                steps_executed=len(checkpoints),
                total_tokens_used=total_tokens,
                compaction_count=compaction_count,
                checkpoints=list(checkpoints),
                compacted_context=context_text,
                diagnostic_detail=None,
            )

        if len(checkpoints) >= active_budget.max_steps:
            return _build_graceful_fallback(
                clean_goal,
                "max_steps_exceeded",
                f"Reached max_steps limit ({active_budget.max_steps})",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        if total_tokens > active_budget.max_total_tokens:
            return _build_graceful_fallback(
                clean_goal,
                "token_budget_exceeded",
                f"Projected tokens {total_tokens} exceeded limit {active_budget.max_total_tokens}",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        if not plan.tool_name or not plan.tool_name.strip():
            return _build_graceful_fallback(
                clean_goal,
                "tool_execution_error",
                "Planner did not provide a valid tool_name for next step",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        clean_tool = plan.tool_name.strip()
        call_args = dict(plan.arguments)

        if detect_cycle(seen_signatures, clean_tool, call_args):
            return _build_graceful_fallback(
                clean_goal,
                "cycle_detected",
                f"Repeated identical tool call detected: {clean_tool} with args {call_args}",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        seen_signatures.add(canonical_call_signature(clean_tool, call_args))

        try:
            raw_observation = tool_executor(clean_tool, call_args)
            if not isinstance(raw_observation, str) or not raw_observation.strip():
                raise ValueError("Tool returned an empty observation")
        except Exception as exc:
            return _build_graceful_fallback(
                clean_goal,
                "tool_execution_error",
                f"{type(exc).__name__}: {exc}",
                checkpoints,
                total_tokens,
                compaction_count,
                context_text,
            )

        record = ToolStepRecord(
            step_number=len(checkpoints) + 1,
            tool_name=clean_tool,
            arguments=call_args,
            observation=raw_observation.strip(),
            tokens_used=plan.estimated_tokens,
        )
        checkpoints.append(record)
        if checkpoint_sink is not None:
            checkpoint_sink(record)

        context_text, did_compact = compact_context_history(
            clean_goal,
            checkpoints,
            max_context_chars=active_budget.max_context_chars,
            keep_recent_steps=active_budget.keep_recent_steps,
        )
        if did_compact:
            compaction_count += 1
