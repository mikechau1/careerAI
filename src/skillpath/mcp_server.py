"""M6-03: MCP server exposing the job, skill-gap and course recommenders as tools.

    python -m skillpath.mcp_server            # serve over stdio

Tools (each one a thin wrapper around the existing M2 function; no ranking logic here):
  search_jobs        hybrid job recommendations (Model 3)          -> recsys.hybrid
  skill_gap          prioritized skill gaps for a target role       -> recsys.skill_gap
  recommend_courses  courses that cover a list of gaps              -> recsys.courses

Every tool returns {"columns": [...], "records": [...], "ignored_skills": [...]}, so a
client can rebuild the same records the in-process function returns, including an empty
result. Cells are JSON values: NaN becomes null and arrays/sets become lists.

The agents use these tools through skillpath.agents.mcp_tools.McpCareerClient. Any other
MCP client (e.g. an MCP-enabled desktop assistant) can connect to the same command.

Inputs are untrusted. Integer inputs are strict (no coercion of "5" or true to 5 or 1),
and the schema publishes the allowed ranges, role families and gap statuses; the server
then applies the same checks as skillpath.validation. Like any MCP SDK 2 server, unknown
arguments are ignored and a list or object sent as a JSON string is parsed. Skills are mapped to canonical names with the
taxonomy, and outputs pass the same schema/safety checks the agents apply
(agents.tools.frame_result). Unexpected errors reach the client only as a generic message;
missing data or model artifacts are reported with the "unavailable:" prefix.
search_jobs needs the prepared TF-IDF cache and Chroma index (see README); it never
builds them. The server receives profile text, so only connect it to trusted clients.
"""

import json
import math
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from skillpath.agents.tools import CareerTools, frame_result
from skillpath.data.roles import ROLE_FAMILIES
from skillpath.profile import Profile
from skillpath.recsys.base import RESULT_COLUMNS
from skillpath.recsys.courses import OUT_COLUMNS
from skillpath.recsys.skill_gap import GAP_STATUSES
from skillpath.validation import MAX_FEEDBACK, MAX_SKILLS, MAX_TEXT, validate_feedback, validate_options, validate_profile

UNAVAILABLE = "unavailable"  # error prefix the client maps back to FileNotFoundError

Role = Literal[tuple(sorted(name for name, _ in ROLE_FAMILIES))]
Skill = Annotated[str, Field(min_length=1, max_length=150)]
Skills = Annotated[list[Skill], Field(max_length=MAX_SKILLS)]
Level = Annotated[str, Field(max_length=20)]  # beginner/intermediate/advanced, any case (checked by validate_profile)


def _count(maximum: int):
    return Annotated[int, Field(strict=True, ge=1, le=maximum)]


class Gap(BaseModel):
    """One skill gap, as skill_gap returns it; other skill_gap columns are not needed."""
    model_config = ConfigDict(extra="ignore")
    skill: Skill
    status: Literal[GAP_STATUSES] = "Missing"


def to_payload(frame: pd.DataFrame, ignored_skills: list[str] | None = None) -> dict[str, Any]:
    """Columns, JSON-safe records and the supplied skills that matched nothing in the taxonomy."""
    records = [{str(key): _plain(value) for key, value in row.items()} for row in frame.to_dict("records")]
    json.dumps(records, allow_nan=False)  # fail here, not in the transport, if anything is still not JSON
    return {"columns": [str(c) for c in frame.columns], "records": records,
            "ignored_skills": sorted(set(ignored_skills or []))}


def _plain(value):
    """Exact JSON-safe copy of a cell. (DataFrame.to_json rounds floats to 10 digits.)"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        items = [_plain(v) for v in value]
        return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if pd.isna(value):  # pd.NA, NaT
        return None
    return str(value)


def _run(function, *args, **kwargs):
    """Call an existing tool; keep internal error text on the server."""
    try:
        return function(*args, **kwargs)
    except (FileNotFoundError, ImportError) as error:
        raise ToolError(f"{UNAVAILABLE}: required local data, model artifacts, or dependencies are missing") from error


def _canonical(tools: CareerTools, skills: list[str]) -> tuple[list[str], list[str]]:
    """Canonical skill names (deduplicated, in order) and the supplied skills the taxonomy doesn't know."""
    tax = _run(tools.taxonomy)
    names = [tax.normalize(s) for s in skills]
    canonical = list(dict.fromkeys(n for n in names if n))
    if skills and not canonical:
        raise ToolError("invalid input: none of the supplied skills match the project taxonomy")
    return canonical, [s for s, n in zip(skills, names) if n is None]


def _profile(tools: CareerTools, *, skills, target_role, text="", title=None,
             skill_levels=None) -> tuple[Profile, list[str]]:
    """A validated Profile with canonical skill names, like the profile agent produces."""
    try:
        validate_profile(Profile(text=text, skills=list(skills), target_role=target_role, title=title,
                                 skill_levels=dict(skill_levels or {})))
    except ValueError as error:
        raise ToolError(f"invalid input: {error}") from error
    canonical, ignored = _canonical(tools, skills)
    levels = {}
    if skill_levels:
        tax = _run(tools.taxonomy)
        levels = {tax.normalize(s): level.lower() for s, level in skill_levels.items() if tax.normalize(s)}
    return Profile(text=text, skills=canonical, target_role=target_role, title=title, skill_levels=levels), ignored


def build_server(tools: CareerTools | None = None) -> MCPServer:
    """The SkillPath MCP server. Inject CareerTools to serve fixtures or a host-managed model."""
    tools = tools if tools is not None else CareerTools()
    server = MCPServer("skillpath", instructions=(
        "Career recommendation tools over a 2024 LinkedIn tech-job dataset and a 2021 Coursera catalog. "
        "Call skill_gap before recommend_courses and pass its records as gaps. Results are dataset records, "
        "not live openings or hiring guarantees."))

    @server.tool()
    def search_jobs(skills: Skills, target_role: Role | None = None,
                    text: Annotated[str, Field(max_length=MAX_TEXT)] = "",
                    title: Annotated[str, Field(max_length=150)] | None = None, k: _count(50) = 10,
                    feedback: Annotated[dict[str, Annotated[int, Field(strict=True)]],
                                        Field(max_length=MAX_FEEDBACK)] | None = None) -> dict[str, Any]:
        """Top-k jobs from the hybrid recommender (Model 3) for a profile.

        skills: the user's skills (aliases like "k8s" are normalized). target_role: optional
        role family. text: optional resume or profile text. feedback: optional {job_id: 1 or -1};
        disliked jobs are excluded and liked ones boost similar jobs. Returns job_id, title,
        role_family, company, location and score."""
        try:
            validate_options(k=k, weeks=6)
            feedback = validate_feedback(dict(feedback or {}))
        except ValueError as error:
            raise ToolError(f"invalid input: {error}") from error
        profile, ignored = _profile(tools, skills=skills, target_role=target_role, text=text, title=title)
        if not profile.skills and not profile.text.strip():
            raise ToolError("invalid input: supply skills or profile text")
        jobs = _run(tools.jobs, profile, k=k, feedback=feedback)
        return to_payload(frame_result(jobs, set(RESULT_COLUMNS)), ignored)

    @server.tool()
    def skill_gap(skills: Skills, target_role: Role, n: _count(20) = 8,
                  skill_levels: Annotated[dict[Skill, Level], Field(max_length=MAX_SKILLS)] | None = None,
                  ) -> dict[str, Any]:
        """The user's most important skill gaps for a target role, highest priority first.

        A skill's share is the fraction of the role's postings that list it. status is Missing,
        or Improve when skill_levels marks the skill as beginner. Returns skill, category, share,
        status, boost and priority."""
        profile, ignored = _profile(tools, skills=skills, target_role=target_role, skill_levels=skill_levels)
        gaps = _run(tools.gaps, profile, n=n)
        return to_payload(frame_result(gaps, {"skill", "status", "priority"}), ignored)

    @server.tool()
    def recommend_courses(gaps: Annotated[list[Gap], Field(max_length=MAX_SKILLS)],
                          per_skill: _count(5) = 3) -> dict[str, Any]:
        """Up to per_skill courses for each gap, no course repeated across gaps.

        gaps: skill_gap records in priority order; each needs "skill" and optionally "status"
        (Missing or Improve, default Missing). Returns gap_skill, course_id, title, provider,
        difficulty, rating, url, matched_skills, match and score."""
        tax = _run(tools.taxonomy)
        rows, ignored = [], []
        for gap in gaps:
            skill = tax.normalize(gap.skill)
            if skill is None:
                ignored.append(gap.skill)
            else:
                rows.append({"skill": skill, "status": gap.status})
        if not rows:
            return to_payload(pd.DataFrame(columns=OUT_COLUMNS), ignored)
        courses = _run(tools.courses, pd.DataFrame(rows, columns=["skill", "status"]), per_skill=per_skill)
        return to_payload(frame_result(courses, set(OUT_COLUMNS)), ignored)

    return server


def main():
    build_server().run("stdio")


if __name__ == "__main__":
    main()
