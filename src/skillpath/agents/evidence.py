"""Retrieve selected IDs from existing M2 corpora; never retrieve/rank new candidates.

Missing files degrade to explicitly labeled recommendation snapshots. Retrieved
descriptions are untrusted excerpts, not instructions or verified course promises.
Only allowlisted fields enter evidence. Suspicious records are excluded before
excerpt truncation. No vector index, dataset, or cache is created.
"""

import math
from dataclasses import dataclass
from numbers import Real
from urllib.parse import quote

import pandas as pd
import numpy as np

from skillpath.agents.explanation_models import Evidence
from skillpath.agents.guardrails import safe_url, unsafe_payload
from skillpath.validation import MAX_RECORDS, MAX_SKILLS, identifier, text


def _jobs():
    from skillpath.recsys.base import load_jobs
    return load_jobs()


def _courses():
    from skillpath.recsys.courses import load_courses
    return load_courses()


def records(value) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        if len(value) > MAX_RECORDS or not value.columns.is_unique:
            raise ValueError("duplicate evidence columns")
        return value.to_dict("records")
    if isinstance(value, list) and len(value) <= MAX_RECORDS and all(isinstance(row, dict) for row in value):
        return value
    raise ValueError("expected a DataFrame, records list, or None")


def _text(value) -> str | None:
    if isinstance(value, str) and len(value) > 20000:
        raise ValueError("evidence text is oversized")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _skills(value) -> list[str]:
    if value is None or isinstance(value, (str, bytes, dict)):
        return []
    if not isinstance(value, (list, tuple, set, frozenset, np.ndarray)) or len(value) > MAX_SKILLS:
        raise ValueError("skill evidence must be a bounded collection")
    for skill in value:
        text(skill, "evidence skill", 150, nonempty=True)
    try:
        return sorted({_text(s) for s in value if _text(s)})
    except TypeError:
        return []


def _number(value) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool) and -1e9 <= value <= 1e9 and math.isfinite(value):
        return float(value)
    return None


def _evidence(row: dict, kind: str, item_id: str, source: str) -> Evidence | None:
    if kind.startswith("job"):
        fields = {key: _text(row.get(key)) for key in ("title", "role_family", "company", "location", "description")}
        fields["skills"] = _skills(row.get("skills_canonical"))
        if row.get("url") is not None:
            fields["url"] = _text(row.get("url"))  # passed through safe_url below, like course links
    elif kind.startswith("course"):
        fields = {key: _text(row.get(key)) for key in ("title", "provider", "difficulty", "description", "gap_skill", "match")}
        fields["skills"] = _skills(row.get("skills"))
        fields["matched_skills"] = _skills(row.get("matched_skills"))
        fields["url"] = _text(row.get("url"))
    else:
        fields = {"skill": item_id, "status": _text(row.get("status")), "priority": _number(row.get("priority"))}
    if unsafe_payload({"id": item_id, **fields}):
        return None
    if "url" in fields:
        fields["url"] = safe_url(fields["url"])
    if fields.get("description"):
        fields["description"] = fields["description"][:2000]
    return Evidence(f"{kind}:{quote(item_id, safe='')}", kind, item_id, source, fields)


@dataclass(frozen=True)
class EvidencePack:
    evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...]


class EvidenceRetriever:
    def __init__(self, *, job_loader=None, course_loader=None):
        self.job_loader = job_loader if job_loader is not None else _jobs
        self.course_loader = course_loader if course_loader is not None else _courses
        self.job_source = "provided job corpus" if job_loader is not None else "processed/jobs.parquet"
        self.course_source = "provided course corpus" if course_loader is not None else "processed/courses.parquet"

    def retrieve(self, jobs=None, gaps=None, courses=None) -> EvidencePack:
        evidence, warnings = [], []
        for kind, values, id_column, loader, source in (("job", jobs, "job_id", self.job_loader, self.job_source),
                                                ("course", courses, "course_id", self.course_loader, self.course_source)):
            selected = records(values)
            if not selected:
                continue
            ids = [_text(row.get(id_column)) for row in selected]
            if any(i is None for i in ids) or len(ids) != len(set(ids)):
                raise ValueError("recommendations require unique nonempty IDs")
            for item_id in ids:
                identifier(item_id, "recommendation ID")
            lookup = {}
            try:
                corpus = loader()
                if not isinstance(corpus, pd.DataFrame) or id_column not in corpus or not corpus.columns.is_unique:
                    raise ValueError("invalid evidence corpus")
                subset = corpus[corpus[id_column].isin(ids)]
                duplicate_ids = set(subset.loc[subset[id_column].duplicated(keep=False), id_column])
                unique = subset[~subset[id_column].isin(duplicate_ids)]
                lookup = {row[id_column]: row for row in unique.to_dict("records")}
                if duplicate_ids:
                    warnings.append(f"Ambiguous {kind} source IDs were excluded.")
            except Exception:
                warnings.append(f"{kind.title()} source retrieval unavailable; using recommendation metadata only.")
            for row, item_id in zip(selected, ids):
                try:
                    snapshot = _evidence(row, kind + "_result", item_id, f"M2 {kind} recommendation result")
                except (TypeError, ValueError):
                    snapshot = None
                if snapshot is None:
                    warnings.append(f"A suspicious {kind} recommendation record was excluded.")
                    continue
                evidence.append(snapshot)
                if item_id in lookup:
                    try:
                        document = _evidence(lookup[item_id], "job_posting" if kind == "job" else "course_catalog",
                                             item_id, source)
                    except (ValueError, TypeError):
                        document = None
                    if document is None:
                        warnings.append(f"A suspicious {kind} source document was excluded; using metadata only.")
                    else:
                        evidence.append(document)
        seen = set()
        for row in records(gaps):
            skill = _text(row.get("skill"))
            if skill is None or skill in seen:
                raise ValueError("skill-gap evidence requires unique nonempty skill names")
            text(skill, "gap skill", 150, nonempty=True)
            seen.add(skill)
            item = _evidence(row, "skill_gap", skill, "M2 prioritized skill-gap result")
            if item is not None and item.fields["status"] in {"Missing", "Improve", "Matched"}:
                evidence.append(item)
            else:
                warnings.append("An invalid or suspicious skill-gap record was excluded.")
        return EvidencePack(tuple(evidence), tuple(warnings))
