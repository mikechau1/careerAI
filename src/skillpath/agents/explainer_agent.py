"""LangGraph adapter; explanation warnings do not change recommendation status."""

from skillpath.agents.explainer import Explainer
from skillpath.agents.state import AgentRun, WorkflowState


def explainer_agent(state: WorkflowState, *, explainer: Explainer) -> dict:
    run = AgentRun(state, "explainer")
    bundle = run.call("explain_recommendations", explainer.explain, state["profile"],
                      jobs=state["jobs"], gaps=state["gaps"], courses=state["courses"],
                      request=state.get("explanation_request", "Explain these career recommendations."))
    if bundle is not None:
        run.warnings.extend(bundle.warnings)
    return run.finish("completed" if bundle is not None else "failed", explanations=bundle,
                      status="partial" if bundle is None and state["status"] == "completed" else state["status"])
