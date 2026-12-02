"""Read stored feedback and call the existing job and skill-gap tools."""

from skillpath.agents.state import AgentRun, WorkflowState
from skillpath.agents.tools import CareerTools, frame_result
from skillpath.memory import MemoryStore
from skillpath.recsys.base import RESULT_COLUMNS
from skillpath.validation import validate_feedback


def job_market_agent(state: WorkflowState, *, tools: CareerTools, memory: MemoryStore | None) -> dict:
    run = AgentRun(state, "job_market")
    profile, feedback = state["profile"], {}
    feedback_ok = True
    if memory is not None and profile.profile_id is not None:
        feedback = run.call("MemoryStore.get_job_feedback", lambda: validate_feedback(memory.get_job_feedback(profile.profile_id)))
        feedback_ok = feedback is not None
    else:
        run.event("MemoryStore.get_job_feedback", "skipped", "No memory store or persisted profile identity supplied.")
    if feedback_ok:
        jobs = run.call("hybrid.recommend", lambda: frame_result(
            tools.jobs(profile, k=state["k"], feedback=feedback), set(RESULT_COLUMNS)))
    else:
        jobs = None
        run.warnings.append("Jobs withheld because stored feedback could not be loaded.")
        run.event("hybrid.recommend", "skipped", "Stored feedback unavailable.")
    gaps = run.call("prioritized_gaps", lambda: frame_result(
        tools.gaps(profile, n=state["n_gaps"]), {"skill", "status", "priority"}))
    status = "ready" if gaps is not None else ("partial" if jobs is not None else "failed")
    return run.finish("completed" if jobs is not None and gaps is not None else "failed",
                      jobs=jobs, gaps=gaps, feedback=feedback or {}, status=status)
