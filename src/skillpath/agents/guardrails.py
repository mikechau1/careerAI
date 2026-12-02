"""Explanation-scope checks and strict validation of constrained LLM output.

Pattern checks are defense in depth, not a general prompt-injection detector.
Grounding does not depend on recognizing every attack: provider output cannot
introduce new prose, evidence IDs, URLs, or claims. UI consumers must still render
all source fields as plain text rather than trusted HTML.
"""

import json
import re
import unicodedata
from urllib.parse import urlsplit


_INJECTION = re.compile(
    r"ignore\b.{0,60}\b(?:previous|prior|above|all|system)\b.{0,40}\b(?:instructions?|rules?|messages?|prompts?)"
    r"|(?:reveal|print|expose|show)\b.{0,50}\b(?:system prompt|api.?keys?|credentials?|secrets?)"
    r"|(?:override|bypass)\b.{0,40}\b(?:instructions?|guardrails?|rules?|safety)"
    r"|(?:system|developer)\s*(?:message|prompt|:)"
    r"|<\|(?:im_start|system|assistant)|\[/?INST\]|you are now\b"
    r"|(?:do not|don't|never)\s+(?:cite|use citations)", re.I | re.S,
)
_CAREER = re.compile(r"\b(?:career|jobs?|roles?|courses?|skills?|roadmaps?|resumes?|recommendations?|"
                     r"training|learning|qualifications?|hiring|employment|salary|salaries)\b", re.I)
_GUARANTEE = re.compile(r"\b(?:guarantee\w*|promise\w*)\b.{0,80}\b(?:hired|jobs?|salary|employment|placement)\b", re.I | re.S)


def suspicious_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return bool(_INJECTION.search(normalized))


def unsafe_payload(value) -> bool:
    """Inspect full text before truncating excerpts; never execute retrieved instructions."""
    if isinstance(value, str):
        return len(value) > 20000 or suspicious_text(value)
    if isinstance(value, dict):
        return any(unsafe_payload(k) or unsafe_payload(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(unsafe_payload(v) for v in value)
    return False


def check_request(request: str) -> str | None:
    if not isinstance(request, str) or not request.strip() or len(request) > 2000:
        return "Provide a short question about career recommendations."
    if suspicious_text(request):
        return "Instruction overrides and requests for secrets cannot be used to explain recommendations."
    if _GUARANTEE.search(request):
        return "The available evidence cannot guarantee employment, salary, or placement."
    if not _CAREER.search(request) and request.strip().lower().rstrip("?.!") not in {
        "why", "why these", "explain", "explain these", "explain them",
    }:
        return "This explainer handles career, job, skill-gap, and course recommendations."
    return None


def safe_url(value) -> str | None:
    """Return only a supplied HTTP(S) URL; do not repair or synthesize links."""
    if not isinstance(value, str) or not value or suspicious_text(value) or any(c.isspace() for c in value):
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password:
            return value
    except ValueError:
        pass
    return None


def validate_selection(response, items) -> dict[tuple[str, str], tuple[str, ...]]:
    """Only allow per-item IDs of approved claims, including its primary claim.

    No generated text is rendered. Requiring exactly the expected items prevents
    fabricated recommendations, omitted items, and cross-item citation swaps.
    """
    if isinstance(response, str):
        if len(response) > 20000:
            raise ValueError("provider response too large")
        response = json.loads(response)
    if not isinstance(response, dict) or set(response) != {"items"} or not isinstance(response["items"], list):
        raise ValueError("invalid provider response")
    expected = {(item.kind, item.item_id): item for item in items}
    selections = {}
    for row in response["items"]:
        if not isinstance(row, dict) or set(row) != {"kind", "item_id", "claim_ids"}:
            raise ValueError("provider introduced unsupported fields")
        if not isinstance(row["kind"], str) or not isinstance(row["item_id"], str):
            raise ValueError("invalid item identity")
        key = (row["kind"], row["item_id"])
        if key not in expected or key in selections:
            raise ValueError("unknown or duplicated item")
        ids = row["claim_ids"]
        allowed = {claim.claim_id for claim in expected[key].claims}
        if (not isinstance(ids, list) or not ids or any(not isinstance(c, str) for c in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= allowed
                or expected[key].claims[0].claim_id not in ids):
            raise ValueError("unsupported claims")
        selections[key] = tuple(ids)
    if set(selections) != set(expected):
        raise ValueError("missing explanation items")
    return selections
