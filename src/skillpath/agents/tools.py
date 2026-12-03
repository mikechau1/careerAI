"""Adapters around existing APIs. No ranking, parsing, or roadmap logic lives here.

Use CareerTools(jobs=prepared_hybrid.recommend) to reuse a caller-managed model.
The default job adapter requires existing, matching TF-IDF and Chroma artifacts;
it refuses to train/refit or build indexes. Existing semantic inference still
requires its sentence-transformer model to be available in the host environment.
Course retrieval disables optional semantic fallback so it cannot hide a failed
embedding lookup or initiate an unrelated model download. Callers can explicitly
inject another configured course tool if desired. No clients load on import.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from skillpath.learning import LearningRoadmap, generate_roadmap
from skillpath.validation import MAX_RECORDS, identifier, text
from skillpath.agents.guardrails import unsafe_payload


def recommend_jobs(profile, *, k, feedback):
    from skillpath.config import CHROMA_DIR
    from skillpath.recsys.base import load_jobs
    from skillpath.recsys.hybrid import HybridRecommender
    from skillpath.recsys.tfidf import CACHE

    if not CACHE.is_file() or not (CHROMA_DIR / "chroma.sqlite3").is_file():
        raise FileNotFoundError("Prepare M2 TF-IDF and Chroma artifacts before running job retrieval")
    import joblib

    cached = joblib.load(CACHE)
    if list(cached["job_ids"]) != load_jobs()["job_id"].tolist():
        raise FileNotFoundError("TF-IDF cache does not match the job corpus; explicit preparation required")
    return HybridRecommender.load().recommend(profile, k=k, feedback=feedback)


def find_gaps(profile, *, n):
    from skillpath.recsys.skill_gap import prioritized_gaps

    return prioritized_gaps(profile, n=n)


def find_courses(gaps, *, per_skill):
    from skillpath.recsys.courses import recommend_courses

    return recommend_courses(gaps, per_skill=per_skill, semantic_fallback=False)


def parse_profile(text, *, target_role):
    from skillpath.resume import parse_resume

    return parse_resume(text, target_role=target_role)


def taxonomy():
    from skillpath.skills.taxonomy import load_taxonomy

    return load_taxonomy()


@dataclass(frozen=True)
class CareerTools:
    """Inject prepared tools for fixture tests or host-managed model lifecycles.

    jobs(profile, *, k, feedback) -> M2 job DataFrame
    gaps(profile, *, n) -> prioritized_gaps DataFrame
    courses(gaps, *, per_skill) -> recommend_courses DataFrame
    roadmap(gaps, courses, *, weeks, known_skills, target_role) -> LearningRoadmap
    parse_profile(text, *, target_role) -> Profile
    taxonomy() -> existing Taxonomy
    """

    jobs: Callable = recommend_jobs
    gaps: Callable = find_gaps
    courses: Callable = find_courses
    roadmap: Callable = generate_roadmap
    parse_profile: Callable = parse_profile
    taxonomy: Callable = taxonomy


def frame_result(value, required: set[str]) -> pd.DataFrame:
    if (not isinstance(value, pd.DataFrame) or len(value) > MAX_RECORDS or not value.columns.is_unique
            or not required <= set(value.columns)):
        raise ValueError("tool returned an invalid DataFrame schema")
    if unsafe_payload(value.to_dict("records")):
        raise ValueError("tool returned unsafe or oversized records")
    for key in ("job_id", "course_id", "skill"):
        if key in required:
            if not value[key].is_unique:
                raise ValueError("tool returned duplicate item identifiers")
            for item in value[key]:
                text(item, "skill", 150, nonempty=True) if key == "skill" else identifier(item)
    return value.copy(deep=True)


def roadmap_result(value) -> LearningRoadmap:
    if not isinstance(value, LearningRoadmap):
        raise ValueError("roadmap tool returned an invalid result")
    return value
