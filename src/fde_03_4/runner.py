"""Bounded multi-step runner with cycle detection, context compaction, and graceful fallback."""

from __future__ import annotations

import copy
import json
import math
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

PlannerFn = Callable[[str, str, int], PlannedStep]  # goal, bounded context, completed-step count
ToolExecutorFn = Callable[[str, dict[str, Any]], str]
ClockMsFn = Callable[[], float]


def _validate_json_value(
    value: Any,
    path: str = "arguments",
    _active_containers: set[int] | None = None,
    _depth: int = 0,
) -> None:
    """Reject lossy, cyclic, excessively nested, or non-standard JSON values."""
    if _depth > 50:
        raise ValueError(f"{path} exceeds the maximum supported nesting depth (50)")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return

    if _active_containers is None:
        _active_containers = set()

    if isinstance(value, (list, dict)):
        identity = id(value)
        if identity in _active_containers:
            raise ValueError(f"{path} contains a circular reference")
        _active_containers.add(identity)
        try:
            if isinstance(value, list):
                for index, item in enumerate(value):
                    _validate_json_value(
                        item, f"{path}[{index}]", _active_containers, _depth + 1
                    )
            else:
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise ValueError(
                            f"{path} contains a non-string dictionary key: {key!r}"
                        )
                    _validate_json_value(
                        item, f"{path}.{key}", _active_containers, _depth + 1
                    )
        finally:
            _active_containers.remove(identity)
        return

    raise ValueError(
        f"{path} contains unsupported JSON value type: {type(value).__name__}"
    )


def canonical_call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Build a deterministic signature from strict, JSON-compatible arguments."""
    clean_tool = _require_non_blank(tool_name, "tool_name")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a dictionary")
    _validate_json_value(arguments)
    normalized_args = json.dumps(
        arguments, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )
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
    """Return context no longer than max_context_chars, preserving the goal and newest useful observations."""
    clean_goal = _require_non_blank(goal, "goal")
    if isinstance(max_context_chars, bool) or not isinstance(max_context_chars, int) or max_context_chars < 1:
        raise ValueError("max_context_chars must be a positive integer")
    if isinstance(keep_recent_steps, bool) or not isinstance(keep_recent_steps, int) or keep_recent_steps < 1:
        raise ValueError("keep_recent_steps must be a positive integer")

    goal_line = f"Goal: {clean_goal}"
    if len(goal_line) > max_context_chars:
        raise ValueError(
            "The goal itself exceeds max_context_chars; increase the context budget or shorten the goal"
        )

    full_lines = [goal_line] + [
        f"Step {rec.step_number} [{rec.tool_name}]: {rec.observation}"
        for rec in checkpoints
    ]
    full_text = "\n".join(full_lines)
    if len(full_text) <= max_context_chars:
        return full_text, False

    remaining = max_context_chars - len(goal_line)
    selected: list[str] = []
    recent = checkpoints[-keep_recent_steps:]
    # Prioritize the newest checkpoint. Older recent items are included only if they fit.
    for rec in reversed(recent):
        header = f"Step {rec.step_number} [{rec.tool_name}]: "
        available = remaining - 1  # newline separator
        if available <= len(header):
            break
        observation = rec.observation
        if len(header) + len(observation) > available:
            observation = observation[: max(0, available - len(header) - 1)].rstrip() + "…"
        line = header + observation
        if len(line) + 1 > remaining:
            break
        selected.append(line)
        remaining -= len(line) + 1
    selected.reverse()

    omitted_count = max(0, len(checkpoints) - len(selected))
    digest = ""
    if omitted_count and remaining > 0:
        digest_text = f"Earlier checkpoints compacted: {omitted_count}"
        if len(digest_text) + 1 <= remaining:
            digest = digest_text

    lines = [goal_line]
    if digest:
        lines.append(digest)
    lines.extend(selected)
    compacted = "\n".join(lines)

    # The goal always fits because an oversized goal is rejected as invalid input; trim the optional digest first if separators or edge cases exceed the limit.
    if len(compacted) > max_context_chars and digest:
        lines.remove(digest)
        compacted = "\n".join(lines)
    if len(compacted) > max_context_chars:
        compacted = goal_line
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
        compacted_context=compacted_context or f"Goal: {goal}",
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
    """Run with cooperative elapsed-time checks, estimated planner-token accounting, and optional checkpoint persistence.

    A synchronous planner/tool call cannot be forcibly interrupted by this function.
    The deadline is checked immediately after each call returns. Use cancellable async
    operations or process isolation when a hard interruption guarantee is required.
    """
    clean_goal = _require_non_blank(goal, "goal")
    active_budget = budget or LoopBudget()
    now_ms: ClockMsFn = clock_ms or (lambda: time.monotonic() * 1000.0)
    start_ms = now_ms()

    checkpoints: list[ToolStepRecord] = []
    seen_signatures: set[str] = set()
    total_tokens = 0
    compaction_count = 0
    context_text, _ = compact_context_history(
        clean_goal, [], active_budget.max_context_chars, active_budget.keep_recent_steps
    )

    def timed_out() -> tuple[bool, float]:
        elapsed = now_ms() - start_ms
        return elapsed >= active_budget.max_elapsed_ms, elapsed

    while True:
        expired, elapsed_ms = timed_out()
        if expired:
            return _build_graceful_fallback(
                clean_goal, "timeout_exceeded",
                f"Elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        try:
            plan = planner(clean_goal, context_text, len(checkpoints))
            if not isinstance(plan, PlannedStep):
                plan = PlannedStep.model_validate(plan)
        except Exception as exc:
            expired, elapsed_ms = timed_out()
            if expired:
                return _build_graceful_fallback(
                    clean_goal, "timeout_exceeded",
                    f"Planner raised {type(exc).__name__} after elapsed time "
                    f"{round(elapsed_ms, 2)} ms reached limit "
                    f"{active_budget.max_elapsed_ms} ms: {exc}",
                    checkpoints, total_tokens, compaction_count, context_text,
                )
            return _build_graceful_fallback(
                clean_goal, "planner_error", f"{type(exc).__name__}: {exc}",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        # Charge the planner estimate even when it proposes completion.
        total_tokens += plan.estimated_tokens

        expired, elapsed_ms = timed_out()
        if expired:
            return _build_graceful_fallback(
                clean_goal, "timeout_exceeded",
                f"Planner returned after elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        # Reaching the budget is a stop, including when the planner says it is done.
        if total_tokens >= active_budget.max_total_tokens:
            return _build_graceful_fallback(
                clean_goal, "token_budget_exceeded",
                f"Estimated planner tokens {total_tokens} reached or exceeded limit {active_budget.max_total_tokens}",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        if plan.done:
            final_text = (plan.final_answer or "").strip()
            if not final_text:
                return _build_graceful_fallback(
                    clean_goal, "planner_error",
                    "Planner marked run done without a non-blank final_answer",
                    checkpoints, total_tokens, compaction_count, context_text,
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
                clean_goal, "max_steps_exceeded",
                f"Reached max_steps limit ({active_budget.max_steps})",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        if not plan.tool_name or not plan.tool_name.strip():
            return _build_graceful_fallback(
                clean_goal, "planner_error",
                "Planner did not provide a valid tool_name for the next step",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        clean_tool = _require_non_blank(plan.tool_name, "tool_name")
        call_args = dict(plan.arguments)
        try:
            signature = canonical_call_signature(clean_tool, call_args)
        except (TypeError, ValueError) as exc:
            return _build_graceful_fallback(
                clean_goal, "planner_error", f"Invalid tool arguments: {exc}",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        if signature in seen_signatures:
            return _build_graceful_fallback(
                clean_goal, "cycle_detected",
                f"Repeated identical tool call detected: {clean_tool} with args {call_args}",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        # Argument validation and signature generation may take time; recheck
        # the deadline immediately before starting the external side effect.
        expired, elapsed_ms = timed_out()
        if expired:
            return _build_graceful_fallback(
                clean_goal, "timeout_exceeded",
                f"Elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms before tool execution",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        seen_signatures.add(signature)

        try:
            raw_observation = tool_executor(clean_tool, copy.deepcopy(call_args))
            if not isinstance(raw_observation, str) or not raw_observation.strip():
                raise ValueError("Tool returned an empty observation")
        except Exception as exc:
            expired, elapsed_ms = timed_out()
            if expired:
                return _build_graceful_fallback(
                    clean_goal, "timeout_exceeded",
                    f"Tool raised {type(exc).__name__} after elapsed time "
                    f"{round(elapsed_ms, 2)} ms reached limit "
                    f"{active_budget.max_elapsed_ms} ms. The tool may have "
                    f"performed an external side effect before raising; reconcile "
                    f"the external state before retrying. Original error: {exc}",
                    checkpoints, total_tokens, compaction_count, context_text,
                )
            return _build_graceful_fallback(
                clean_goal, "tool_execution_error",
                f"{type(exc).__name__}: {exc}. The tool may have performed an "
                "external side effect before raising; reconcile the external "
                "state before retrying.",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        # Bound what is retained and forwarded; the raw response has already been
        # received, so this does not cap the provider/network response allocation.
        clean_observation = raw_observation.strip()
        if len(clean_observation) > active_budget.max_observation_chars:
            clean_observation = clean_observation[: active_budget.max_observation_chars - 1] + "…"

        record = ToolStepRecord(
            step_number=len(checkpoints) + 1,
            tool_name=clean_tool,
            arguments=call_args,
            observation=clean_observation,
            estimated_tokens=plan.estimated_tokens,
        )
        checkpoints.append(record)

        # Check immediately after the synchronous tool call and checkpoint creation.
        # Preserve the in-memory result even when the deadline has already expired.
        expired, elapsed_ms = timed_out()
        if expired:
            return _build_graceful_fallback(
                clean_goal, "timeout_exceeded",
                f"Tool returned after elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms; external persistence was skipped",
                checkpoints, total_tokens, compaction_count, context_text,
            )

        if checkpoint_sink is not None:
            try:
                # Give callbacks a copy so they cannot mutate the runner's checkpoint.
                checkpoint_sink(record.model_copy(deep=True))
            except Exception as exc:
                return _build_graceful_fallback(
                    clean_goal, "checkpoint_persistence_error",
                    f"Checkpoint callback failed after tool execution: {type(exc).__name__}: {exc}. "
                    "The tool may already have executed; reconcile before retrying.",
                    checkpoints, total_tokens, compaction_count, context_text,
                )
            expired, elapsed_ms = timed_out()
            if expired:
                return _build_graceful_fallback(
                    clean_goal, "timeout_exceeded",
                    f"Checkpoint callback returned after elapsed time {round(elapsed_ms, 2)} ms reached limit {active_budget.max_elapsed_ms} ms",
                    checkpoints, total_tokens, compaction_count, context_text,
                )

        context_text, did_compact = compact_context_history(
            clean_goal, checkpoints,
            max_context_chars=active_budget.max_context_chars,
            keep_recent_steps=active_budget.keep_recent_steps,
        )
        if did_compact:
            compaction_count += 1
