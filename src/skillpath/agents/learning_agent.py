"""Reuse course recommendations and M3-04, preserving useful partial results."""

import pandas as pd

from skillpath.agents.state import AgentRun, WorkflowState
from skillpath.agents.tools import frame_result, roadmap_result
from skillpath.agents.capabilities import LearningTools
from skillpath.recsys.courses import OUT_COLUMNS


def learning_agent(state: WorkflowState, *, tools: LearningTools) -> dict:
    run = AgentRun(state, "learning")
    gaps, profile = state["gaps"], state["profile"]
    if gaps.empty:
        courses = pd.DataFrame(columns=OUT_COLUMNS)
        run.event("recommend_courses", "skipped", "No skill gaps; no course retrieval needed.")
    else:
        courses = run.call("recommend_courses", lambda: frame_result(
            tools.courses(gaps.copy(deep=True), per_skill=state["per_skill"]), set(OUT_COLUMNS)))
    if courses is None:
        run.warnings.append("Course retrieval failed; roadmap retains gaps without catalog coverage.")
    roadmap = run.call("generate_roadmap", lambda: roadmap_result(tools.roadmap(
        gaps.copy(deep=True), courses.copy(deep=True) if courses is not None else pd.DataFrame(columns=OUT_COLUMNS),
        weeks=state["weeks"], known_skills=list(profile.skills), target_role=profile.target_role)))
    if roadmap is not None:
        run.warnings.extend(roadmap.warnings)
    status = "completed" if not run.issues else "partial"
    return run.finish("completed" if roadmap is not None else "failed",
                      courses=courses, roadmap=roadmap, status=status)
