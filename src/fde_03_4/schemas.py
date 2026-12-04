"""Strict Pydantic v2 schemas for bounded agent loops and graceful failure."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TerminationReason = Literal[
    "completed",
    "max_steps_exceeded",
    "token_budget_exceeded",
    "timeout_exceeded",
    "cycle_detected",
    "tool_execution_error",
    "planner_error",
    "checkpoint_persistence_error",
]


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, not bool")
    if value < 1:
        raise ValueError(f"{field_name} must be at least 1")
    return value


class LoopBudget(BaseModel):
    """Execution ceilings for a bounded multi-step workflow."""

    model_config = ConfigDict(extra="forbid", strict=True)

    max_steps: int = Field(default=5)
    max_total_tokens: int = Field(default=4000)
    max_elapsed_ms: int = Field(default=10000)
    max_context_chars: int = Field(default=1200)
    max_observation_chars: int = Field(default=4000)
    keep_recent_steps: int = Field(default=2)

    @field_validator(
        "max_steps",
        "max_total_tokens",
        "max_elapsed_ms",
        "max_context_chars",
        "max_observation_chars",
        "keep_recent_steps",
    )
    @classmethod
    def _validate_positive_ints(cls, value: int, info) -> int:
        return _require_positive_int(value, info.field_name)


class PlannedStep(BaseModel):
    """Next action proposed by a planner step."""

    model_config = ConfigDict(extra="forbid", strict=True)

    done: bool = False
    final_answer: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    estimated_tokens: int = Field(default=200)

    @field_validator("estimated_tokens")
    @classmethod
    def _validate_tokens(cls, value: int) -> int:
        return _require_positive_int(value, "estimated_tokens")

    @model_validator(mode="after")
    def _validate_action_shape(self) -> "PlannedStep":
        if self.done:
            if self.final_answer is None or not self.final_answer.strip():
                raise ValueError("done=True requires a non-blank final_answer")
            if self.tool_name is not None or self.arguments:
                raise ValueError("done=True cannot include a tool_name or tool arguments")
        else:
            if self.final_answer is not None:
                raise ValueError("done=False cannot include a final_answer")
            if self.tool_name is None or not self.tool_name.strip():
                raise ValueError("done=False requires a non-blank tool_name")
        return self


class ToolStepRecord(BaseModel):
    """Persisted checkpoint for a single executed tool step."""

    model_config = ConfigDict(extra="forbid", strict=True)

    step_number: int
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    observation: str = Field(min_length=1)
    estimated_tokens: int

    @field_validator("step_number", "estimated_tokens")
    @classmethod
    def _validate_step_ints(cls, value: int, info) -> int:
        return _require_positive_int(value, info.field_name)

    @field_validator("tool_name", "observation")
    @classmethod
    def _validate_step_text(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)


class BoundedLoopResult(BaseModel):
    """Structured final or fallback outcome from a bounded agent run."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["completed", "stopped_gracefully"]
    termination_reason: TerminationReason
    summary: str = Field(min_length=1)
    steps_executed: int = Field(ge=0)
    total_tokens_used: int = Field(ge=0)
    compaction_count: int = Field(ge=0)
    checkpoints: list[ToolStepRecord] = Field(default_factory=list)
    compacted_context: str = Field(min_length=1)
    diagnostic_detail: str | None = None

    @field_validator("summary", "compacted_context")
    @classmethod
    def _validate_non_blank_outputs(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)
