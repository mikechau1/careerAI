"""Schedule M2 recommendations without ranking courses or calling external services.

    from skillpath.learning import generate_roadmap
    from skillpath.recsys.skill_gap import prioritized_gaps
    from skillpath.recsys.courses import recommend_courses

    gaps = prioritized_gaps(profile)
    courses = recommend_courses(gaps, semantic_fallback=False)
    plan = generate_roadmap(gaps, courses, weeks=6, known_skills=profile.skills,
                            target_role=profile.target_role)
    payload = plan.to_dict()

Optional M2 association-rule reuse stays upstream: pass gap_boost(profile.skills,
role_family=profile.target_role) as boost= to prioritized_gaps(). The resulting
priority is consumed unchanged here. Co-occurrence never implies a prerequisite.

Inputs use M2's exact canonical skill names. Required gap columns are skill,
status, priority; Matched rows count as known skills. Recommended course rows
require gap_skill, course_id, title, matched_skills; provider/url are optional.
None or an empty course frame means no catalog coverage. Course input order is
preserved; duplicate IDs with conflicting metadata are rejected. Shared courses
appear once in plan.courses and can be referenced by multiple topics/weeks.

Prerequisites default to labeled study-order suggestions. An explicit mapping
replaces those suggestions completely. Missing dependencies become Foundation
topics; known skills satisfy dependencies, but Improve gaps still need study.
Dependencies are introduced in strictly earlier weeks. A dependency chain that
cannot fit in the requested duration raises ValueError rather than being hidden.
Every nonempty plan has exactly 4-8 weeks. Empty/all-Matched gaps return no weeks
and an explanatory warning. Invalid input raises ValueError. Inputs are not mutated.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from numbers import Real

import pandas as pd

from skillpath.learning.models import CourseReference, LearningRoadmap, LearningTopic, RoadmapWeek
from skillpath.learning.prerequisites import SUGGESTED_PREREQUISITES


def _name(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _names(values, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be a collection of skill names")
    return tuple(sorted({_name(value, label) for value in values}))


def _optional_text(value, label: str) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    raise ValueError(f"{label} must be text or null")


def _require_columns(frame, columns: set[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{label} must be a pandas DataFrame")
    if frame.empty and len(frame.columns) == 0:
        return
    if not frame.columns.is_unique or not columns <= set(frame.columns):
        raise ValueError(f"{label} requires unique columns including {', '.join(sorted(columns))}")


def _read_gaps(gaps: pd.DataFrame) -> tuple[dict, set[str]]:
    _require_columns(gaps, {"skill", "status", "priority"}, "gaps")
    records, known = {}, set()
    for row in gaps.to_dict("records"):
        skill = _name(row["skill"], "skill")
        status, priority = row["status"], row["priority"]
        if not isinstance(status, str) or status not in ("Missing", "Improve", "Matched"):
            raise ValueError("gap status must be Missing, Improve, or Matched")
        if isinstance(priority, bool) or not isinstance(priority, Real) or not math.isfinite(priority) or priority < 0:
            raise ValueError("gap priority must be a finite, nonnegative number")
        if skill in records and records[skill][0] != status:
            raise ValueError(f"conflicting gap statuses for {skill}")
        records[skill] = (status, max(float(priority), records.get(skill, (status, 0.0))[1]))
        if status == "Matched":
            known.add(skill)
    return {s: value for s, value in records.items() if value[0] != "Matched"}, known


def _course_references(courses, skills: set[str]) -> tuple[tuple[CourseReference, ...], dict]:
    references, by_skill = {}, {skill: [] for skill in skills}
    if courses is None:
        return (), by_skill
    _require_columns(courses, {"gap_skill", "course_id", "title", "matched_skills"}, "courses")
    for row in courses.to_dict("records"):
        owner = _name(row["gap_skill"], "gap_skill")
        covered = ({owner} | set(_names(row["matched_skills"], "matched_skills"))) & skills
        reference = CourseReference(
            _name(row["course_id"], "course_id"), _name(row["title"], "course title"),
            _optional_text(row.get("provider"), "provider"), _optional_text(row.get("url"), "url"),
        )
        if reference.course_id in references and references[reference.course_id] != reference:
            raise ValueError(f"conflicting metadata for course {reference.course_id}")
        if not covered:
            continue
        references[reference.course_id] = reference
        for skill in sorted(covered):
            if reference.course_id not in by_skill[skill]:
                by_skill[skill].append(reference.course_id)
    return tuple(references.values()), by_skill


def generate_roadmap(
    gaps: pd.DataFrame,
    courses: pd.DataFrame | None = None,
    *,
    weeks: int = 6,
    known_skills: Iterable[str] = (),
    prerequisites: Mapping[str, Sequence[str]] | None = None,
    target_role: str | None = None,
) -> LearningRoadmap:
    """Build a deterministic study sequence; see the module docstring for contracts.

    This function performs no file I/O, model loading, catalog lookup, or LLM
    calls. Supplied course references identify resources/sections to study, not a
    promise to finish whole courses within a week. Missing durations prevent a
    reliable workload estimate. known_skills should usually be Profile.skills.
    """
    if type(weeks) is not int or not 4 <= weeks <= 8:
        raise ValueError("weeks must be an integer from 4 through 8")
    if target_role is not None:
        target_role = _name(target_role, "target_role")
    records, matched = _read_gaps(gaps)
    known = (set(_names(known_skills, "known_skills")) | matched) - records.keys()
    mapping = SUGGESTED_PREREQUISITES if prerequisites is None else prerequisites
    if not isinstance(mapping, Mapping):
        raise ValueError("prerequisites must map skill names to collections of prerequisites")
    dependencies = {_name(s, "prerequisite skill"): _names(p, "prerequisites") for s, p in mapping.items()}
    basis = "suggested learning order" if prerequisites is None else "caller-supplied"
    if not records:
        # Still validate the course schema instead of silently accepting malformed inputs.
        _course_references(courses, set())
        return LearningRoadmap(target_role, (), (), ("No Missing or Improve skill gaps; no roadmap generated.",))

    graph, visiting = {}, set()
    def visit(skill, inherited_priority):
        if skill in known:
            return
        if skill in visiting:
            raise ValueError(f"prerequisite cycle involving {skill}")
        if skill not in records:
            records[skill] = ("Foundation", inherited_priority)
        elif records[skill][0] == "Foundation":
            records[skill] = ("Foundation", max(records[skill][1], inherited_priority))
        if skill in graph:
            return
        visiting.add(skill)
        for prerequisite in dependencies.get(skill, ()):
            visit(prerequisite, records[skill][1])
        graph[skill] = tuple(p for p in dependencies.get(skill, ()) if p not in known)
        visiting.remove(skill)

    for skill in sorted(records, key=lambda s: (-records[s][1], s)):
        visit(skill, records[skill][1])

    # visit() adds prerequisites before their dependents, so this order is topological.
    depth = {}
    for skill, parents in graph.items():
        depth[skill] = 1 + max((depth[p] for p in parents), default=0)
    if max(depth.values()) > weeks:
        raise ValueError(f"prerequisite chain requires at least {max(depth.values())} weeks; requested {weeks}")
    children = {s: [] for s in graph}
    for skill, parents in graph.items():
        for parent in parents:
            children[parent].append(skill)
    tail = {}
    for skill in reversed(graph):
        tail[skill] = 1 + max((tail[c] for c in children[skill]), default=0)

    references, by_skill = _course_references(courses, set(graph))
    topics, warnings = {}, [
        "Weekly groups are suggested study sequences, not course-completion estimates; course durations are unavailable.",
        "Association-rule boosts affect supplied priorities only; co-occurrence is not a prerequisite.",
    ]
    if prerequisites is None:
        warnings.append("Default prerequisites are suggested learning dependencies, not official course requirements.")
    for skill in graph:
        status, priority = records[skill]
        notes = []
        if status == "Foundation":
            notes.append("Added as a learning dependency; not an original market skill gap.")
        if not by_skill[skill]:
            notes.append("No matching course was supplied; use a self-directed exercise and locate a suitable resource.")
            warnings.append(f"No matching course supplied for {skill}; topic retained.")
        topics[skill] = LearningTopic(skill, status, priority, dependencies.get(skill, ()), basis,
                                      tuple(by_skill[skill]), tuple(notes))

    result, completed = [], set()
    for number in range(1, weeks + 1):
        pending = set(graph) - completed
        if pending:
            ready = sorted((s for s in pending if set(graph[s]) <= completed),
                           key=lambda s: (-records[s][1], s))
            # Reserve enough future weeks for every dependency chain. There is no
            # invented hours/course-duration capacity limit on independent topics.
            mandatory = [s for s in ready if weeks - tail[s] + 1 <= number]
            count = max(len(mandatory), math.ceil(len(pending) / (weeks - number + 1)))
            selected = mandatory + [s for s in ready if s not in mandatory][:max(0, count - len(mandatory))]
            objectives = tuple(
                (f"Strengthen {s} with an intermediate exercise and explain the design choices."
                 if records[s][0] == "Improve" else
                 f"Explain the core concepts of {s} and build a small working example.")
                for s in selected
            )
            result.append(RoadmapWeek(number, "learn", tuple(topics[s] for s in selected), objectives))
            completed.update(selected)
        else:
            selected = sorted(topics, key=lambda s: (depth[s], -records[s][1], s))
            action = ("Complete and review a small project combining " if number == weeks else
                      "Practice the introduced skills in a progressively extended exercise: ")
            objectives = (action + ", ".join(selected) + ".",
                          "Document the result, test your understanding, and record remaining questions.")
            result.append(RoadmapWeek(number, "practice", tuple(topics[s] for s in selected), objectives))
    return LearningRoadmap(target_role, tuple(result), references, tuple(warnings))
