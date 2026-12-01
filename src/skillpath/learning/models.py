"""Structured roadmap output; use LearningRoadmap.to_dict() for UI/agent payloads."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CourseReference:
    course_id: str
    title: str
    provider: str | None
    url: str | None


@dataclass(frozen=True)
class LearningTopic:
    skill: str
    status: str  # Missing, Improve, or Foundation (an added learning dependency)
    priority: float
    prerequisites: tuple[str, ...]
    prerequisite_basis: str  # suggested learning order or caller-supplied
    course_ids: tuple[str, ...]  # references into LearningRoadmap.courses
    notes: tuple[str, ...]


@dataclass(frozen=True)
class RoadmapWeek:
    number: int
    phase: str  # learn or practice
    topics: tuple[LearningTopic, ...]
    objectives: tuple[str, ...]


@dataclass(frozen=True)
class LearningRoadmap:
    target_role: str | None
    weeks: tuple[RoadmapWeek, ...]
    courses: tuple[CourseReference, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return nested dataclass values suitable for json.dumps(), agents, or UI."""
        return asdict(self)
