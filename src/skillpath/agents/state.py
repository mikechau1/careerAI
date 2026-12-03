"""Explicit graph state, deterministic execution events, and public results."""

from dataclasses import asdict, dataclass
from typing import Any, TypedDict
from collections.abc import Callable

import pandas as pd

from skillpath.learning import LearningRoadmap
from skillpath.profile import Profile
from skillpath.agents.explanation_models import ExplanationBundle


@dataclass(frozen=True)
class ExecutionEvent:
    agent: str
    tool: str | None
    status: str  # started, completed, failed, skipped, clarification_required
    detail: str


@dataclass(frozen=True)
class WorkflowIssue:
    agent: str
    tool: str
    code: str  # unavailable or tool_failed
    message: str


class WorkflowState(TypedDict, total=False):
    audit_sink: Callable
    audit_failed: bool
    profile: Profile | None
    profile_id: str | None
    target_role: str | None
    weeks: int
    k: int
    n_gaps: int
    per_skill: int
    status: str
    feedback: dict[str, int]
    jobs: pd.DataFrame | None
    gaps: pd.DataFrame | None
    courses: pd.DataFrame | None
    roadmap: LearningRoadmap | None
    clarifications: list[str]
    warnings: list[str]
    issues: list[WorkflowIssue]
    trace: list[ExecutionEvent]
    explanation_request: str
    explanations: ExplanationBundle | None


@dataclass(frozen=True)
class WorkflowResult:
    status: str  # completed, partial, clarification_required, failed
    profile: Profile | None
    jobs: list[dict[str, Any]]
    gaps: list[dict[str, Any]]
    courses: list[dict[str, Any]]
    roadmap: LearningRoadmap | None
    feedback: dict[str, int]
    clarifications: tuple[str, ...]
    warnings: tuple[str, ...]
    issues: tuple[WorkflowIssue, ...]
    trace: tuple[ExecutionEvent, ...]
    explanations: ExplanationBundle | None = None

    def to_dict(self) -> dict:
        """Nested values suitable for JSON serialization and future agent/UI consumers."""
        return asdict(self)


class AgentRun:
    """Per-node trace/error bookkeeping; failures never retry or expose raw inputs."""

    def __init__(self, state: WorkflowState, agent: str):
        self.agent = agent
        self.trace = list(state.get("trace", []))
        self.issues = list(state.get("issues", []))
        self.warnings = list(state.get("warnings", []))
        self.audit_sink = state.get("audit_sink")
        self.audit_failed = state.get("audit_failed", False)
        self.event(None, "started", "Agent started.")

    def event(self, tool: str | None, status: str, detail: str) -> None:
        self.trace.append(ExecutionEvent(self.agent, tool, status, detail))
        self._log(tool, status)

    def _log(self, tool, status):
        if self.audit_sink is not None and not self.audit_failed:
            try:
                self.audit_sink(self.agent, tool, status)
            except Exception:
                self.audit_failed = True

    def call(self, tool: str, function, *args, **kwargs):
        self._log(tool, "started")
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            code = "unavailable" if isinstance(error, (FileNotFoundError, ImportError)) else "tool_failed"
            message = ("Required local data, model artifacts, or dependencies are unavailable."
                       if code == "unavailable" else "Tool failed; verify its inputs and local configuration.")
            self.issues.append(WorkflowIssue(self.agent, tool, code, message))
            self.event(tool, "failed", message)
            return None
        self.event(tool, "completed", "Tool completed.")
        return result

    def finish(self, event_status: str, **updates) -> dict:
        self.event(None, event_status, "Agent finished.")
        if self.audit_failed:
            message = "Local execution logging is unavailable; check log directory access."
            if message not in self.warnings:
                self.warnings.append(message)
            if updates.get("status") == "completed":
                updates["status"] = "partial"
        return {"trace": self.trace, "issues": self.issues, "warnings": self.warnings,
                "audit_failed": self.audit_failed, **updates}
