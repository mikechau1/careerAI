"""Shared pieces for the job recommenders (Models 1-3).

Every recommender exposes the same call:

    recommend(profile: Profile, k: int = 10, role_family: str | None = None) -> pd.DataFrame

It returns the top-k jobs sorted by `score` (higher is better), with the columns in
RESULT_COLUMNS, plus any OPTIONAL_RESULT_COLUMNS the job corpus has (e.g. `url`, the original
posting link). `role_family` is an optional hard filter, for when the user wants only jobs in
one family. Evaluation never sets it, so models are compared on ranking alone.
"""

from functools import lru_cache

import pandas as pd

from skillpath.config import DATA_DIR, PROCESSED_DIR

JOBS = PROCESSED_DIR / "jobs.parquet"
MODELS_DIR = DATA_DIR / "models"  # cached fitted models (git-ignored)
RESULT_COLUMNS = ["job_id", "title", "role_family", "company", "location", "score"]
# Returned when present, but not required: a corpus without links still works.
OPTIONAL_RESULT_COLUMNS = ["url"]


def result_columns(frame: pd.DataFrame) -> list[str]:
    return RESULT_COLUMNS + [c for c in OPTIONAL_RESULT_COLUMNS if c in frame.columns]


@lru_cache(maxsize=1)
def load_jobs() -> pd.DataFrame:
    """The processed tech jobs (M1-04) with canonical skills (M1-07) and the posting link as `url`."""
    cols = ["job_id", "title", "role_family", "company", "location", "level", "description",
            "skills_listed", "skills_canonical", "job_link"]
    return pd.read_parquet(JOBS, columns=cols).rename(columns={"job_link": "url"})


def job_document(jobs: pd.DataFrame, max_desc_chars: int | None = None) -> pd.Series:
    """The text each model indexes for a job: title (twice, for weight), skills, description."""
    desc = jobs["description"] if max_desc_chars is None else jobs["description"].str[:max_desc_chars]
    skills = jobs["skills_canonical"].map(", ".join)
    return jobs["title"] + ". " + jobs["title"] + ". Skills: " + skills + ". " + desc


def top_k(jobs: pd.DataFrame, scores, k: int, role_family: str | None = None) -> pd.DataFrame:
    out = jobs.assign(score=scores)
    if role_family:
        out = out[out["role_family"] == role_family]
    return out.nlargest(k, "score")[result_columns(out)].reset_index(drop=True)
