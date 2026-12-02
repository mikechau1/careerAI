"""Structured, cited explanations for dashboard/chat consumers."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    kind: str
    item_id: str
    source: str
    fields: dict[str, Any]


@dataclass(frozen=True)
class GroundedClaim:
    claim_id: str
    text: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class RecommendationExplanation:
    kind: str  # job or course
    item_id: str
    title: str
    mode: str  # deterministic or llm
    claims: tuple[GroundedClaim, ...]
    caveats: tuple[str, ...]


@dataclass(frozen=True)
class ExplanationBundle:
    status: str  # completed, blocked, or empty
    items: tuple[RecommendationExplanation, ...]
    evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...]
    provider_status: str  # not_configured, used, failed, rejected, or not_called
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)
