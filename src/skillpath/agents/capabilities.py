"""Per-agent tool registries. These limit exposed APIs, not Python execution."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProfileTools:
    parse_profile: Callable
    taxonomy: Callable
    get_profile: Callable | None = None


@dataclass(frozen=True, slots=True)
class JobMarketTools:
    jobs: Callable
    gaps: Callable
    get_job_feedback: Callable | None = None


@dataclass(frozen=True, slots=True)
class LearningTools:
    courses: Callable
    roadmap: Callable
