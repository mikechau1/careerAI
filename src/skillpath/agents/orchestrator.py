"""M3-02 workflow with M3-03 grounded explanations; credential-free by default.

    from skillpath.agents import CareerOrchestrator, CareerTools
    tools = CareerTools(jobs=prepared_hybrid.recommend)
    result = CareerOrchestrator(tools=tools, memory=existing_store).run(
        profile_id=saved_profile_id, weeks=6, k=10)
    payload = result.to_dict()

Alternatively pass profile=Profile(...) without memory. A target_role= override
is explicit; no role is guessed from a resume headline. Empty skills can be
extracted by the existing resume parser. Profiles are copied, never auto-saved.
Memory is opt-in and read-only here; no sessions, messages, or databases are
created. Each run starts fresh. Explanations use a deterministic fallback unless
an explicit provider-enabled Explainer is supplied. There is no checkpointer,
retry loop, or automatic artifact preparation. The graph is available as .graph
for inspection; use .run() to initialize all fields and avoid reusing stale state.

completed means the configured tools completed, not that every gap has a course
or that the user has gaps. partial retains successful upstream outputs when a
tool fails. clarification_required stops before recommendation calls. failed
means no usable recommendation/gap results or profile preparation failed.
Result records preserve M2 columns; roadmap is the existing M3-04 dataclass.
Raw exception strings and profile/resume text are never included in traces.
explanation_request scopes the explanation only, not the recommendation workflow.
Check explanations.status separately: a blocked explanation does not invalidate
otherwise successful recommendations. Provider failures use the grounded fallback.
"""

from functools import partial

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from skillpath.agents.job_market_agent import job_market_agent
from skillpath.agents.learning_agent import learning_agent
from skillpath.agents.profile_agent import profile_agent
from skillpath.agents.explainer import Explainer
from skillpath.agents.explainer_agent import explainer_agent
from skillpath.agents.state import WorkflowResult, WorkflowState
from skillpath.agents.tools import CareerTools
from skillpath.agents.requests import parse_request
from skillpath.agents.specialists import specialist_tools
from skillpath.agents.audit import ExecutionLog
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.validation import validate_options


def _records(frame: pd.DataFrame | None) -> list[dict]:
    if frame is None:
        return []
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


class CareerOrchestrator:
    """Reusable compiled graph with fresh, isolated state for each invocation."""

    def __init__(self, *, tools: CareerTools | None = None, memory: MemoryStore | None = None,
                 explainer: Explainer | None = None):
        tools = tools if tools is not None else CareerTools()
        graph = StateGraph(WorkflowState)
        self.agent_tools = specialist_tools(tools, memory)
        for name, tool in self.agent_tools.items():
            graph.add_node(name, lambda state, specialist=tool: specialist.invoke({"state": state}))
        graph.add_node("explainer_agent", partial(explainer_agent, explainer=explainer if explainer is not None else Explainer()))
        graph.add_edge(START, "profile_agent")
        graph.add_conditional_edges("profile_agent", lambda s: "jobs" if s["status"] == "ready" else "stop",
                                    {"jobs": "job_market_agent", "stop": END})
        graph.add_conditional_edges("job_market_agent", lambda s: "learn" if s["gaps"] is not None else
                                    ("explain" if s["jobs"] is not None else "stop"),
                                    {"learn": "learning_agent", "explain": "explainer_agent", "stop": END})
        graph.add_edge("learning_agent", "explainer_agent")
        graph.add_edge("explainer_agent", END)
        self.graph = graph.compile()

    def handle_request(self, request: str, profile: Profile | None = None, *, profile_id: str | None = None,
                       target_role: str | None = None, weeks: int = 6, k: int = 10,
                       n_gaps: int = 8, per_skill: int = 3) -> WorkflowResult:
        """Explicitly execute a supported command through the existing complete workflow.

        Identity and profile inputs are supplied by the caller, never inferred from
        request text. An explicit role in the request affects this run only.
        Historical chat remains an explanation-only consumer of existing results.
        """
        command = parse_request(request)
        if profile is None and profile_id is None:
            raise ValueError("Supply a Profile or an explicit saved profile ID.")
        if command.target_role and target_role and command.target_role != target_role:
            raise ValueError("The requested role conflicts with the explicit target role.")
        return self.run(profile, profile_id=profile_id, target_role=command.target_role or target_role,
                        weeks=weeks, k=k, n_gaps=n_gaps, per_skill=per_skill)

    def run(self, profile: Profile | None = None, *, profile_id: str | None = None,
            target_role: str | None = None, weeks: int = 6, k: int = 10,
            n_gaps: int = 8, per_skill: int = 3,
            explanation_request: str = "Explain these career recommendations.") -> WorkflowResult:
        """Return structured results/clarifications. Invalid numeric options raise ValueError."""
        validate_options(k=k, weeks=weeks, n_gaps=n_gaps, per_skill=per_skill)
        # callbacks=[] alone does not disable environment-enabled external tracing.
        with tracing_context(enabled=False):
            state = self.graph.invoke({
                "profile": profile, "profile_id": profile_id, "target_role": target_role,
                "weeks": weeks, "k": k, "n_gaps": n_gaps, "per_skill": per_skill,
                "status": "pending", "feedback": {}, "jobs": None, "gaps": None,
                "courses": None, "roadmap": None, "clarifications": [], "warnings": [],
                "issues": [], "trace": [], "audit_sink": ExecutionLog(), "audit_failed": False,
                "explanation_request": explanation_request, "explanations": None,
            }, config={"recursion_limit": 8, "callbacks": []})
        return WorkflowResult(
            state["status"], state["profile"], _records(state["jobs"]), _records(state["gaps"]),
            _records(state["courses"]), state["roadmap"], state["feedback"],
            tuple(state["clarifications"]), tuple(state["warnings"]), tuple(state["issues"]), tuple(state["trace"]),
            state["explanations"],
        )
