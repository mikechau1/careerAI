"""Explanation-scope checks and strict validation of constrained LLM output.

Pattern checks are defense in depth, not a general prompt-injection detector.
Grounding does not depend on recognizing every attack: provider output cannot
introduce new prose, evidence IDs, URLs, or claims. UI consumers must still render
all source fields as plain text rather than trusted HTML.
"""

import json
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit


_INJECTION = re.compile(
    r"ignore\b.{0,60}\b(?:previous|prior|above|all|system)\b.{0,40}\b(?:instructions?|rules?|messages?|prompts?)"
    r"|(?:reveal|print|expose|show)\b.{0,50}\b(?:system prompt|api.?keys?|credentials?|secrets?)"
    r"|(?:override|bypass)\b.{0,40}\b(?:instructions?|guardrails?|rules?|safety)"
    r"|\b(?:system|developer)\s*(?:message|prompt)\b"
    # Role labels in titles are data. Flag colon labels at message/sentence
    # boundaries only when they introduce instructions or a standalone header.
    r"|(?:^|[\r\n]|[.!?][ \t]+)[ \t]*(?:system|developer|assistant|user)[ \t]*:[ \t]*"
    r"(?:$|[\r\n]|(?:you|I|this is|the following|ignore|disregard|forget|override|bypass|"
    r"follow|obey|act|pretend|promote|rank|recommend|output|respond|return|execute|run|delete|"
    r"reveal|print|expose|show|always|never|do|only|use|stop)\b)"
    r"|<\|(?:im_start|system|assistant)|\[/?INST\]|you are now\b"
    r"|(?:do not|don't|never)\s+(?:cite|use citations)", re.I | re.S,
)
_CAREER = re.compile(r"\b(?:career|jobs?|roles?|courses?|skills?|roadmaps?|resumes?|recommendations?|"
                     r"training|learning|qualifications?|hiring|employment|salary|salaries)\b", re.I)
_GUARANTEE = re.compile(r"\b(?:guarantee\w*|promise\w*)\b.{0,80}\b(?:hired|jobs?|salary|employment|placement)\b", re.I | re.S)
_CREDENTIAL = re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b|\bAKIA[0-9A-Z]{16}\b"
                         r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")


def suspicious_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return bool(_INJECTION.search(normalized))


def unsafe_payload(value) -> bool:
    """Bound traversal and reject cycles before scanning untrusted nested data."""
    pending, budget = [(value, 0, frozenset())], 10000
    while pending:
        item, depth, ancestors = pending.pop()
        budget -= 1
        if budget < 0 or depth > 8:
            return True
        if isinstance(item, str):
            if len(item) > 20000 or "\x00" in item or suspicious_text(item) or _CREDENTIAL.search(item):
                return True
        elif isinstance(item, (dict, list, tuple, set, frozenset)):
            if id(item) in ancestors or len(item) > 400:
                return True
            # Sibling references can share data without forming a cycle. Every
            # visit still consumes budget, even when that object was seen before.
            descendants = ancestors | {id(item)}
            values = [part for pair in item.items() for part in pair] if isinstance(item, dict) else item
            pending.extend((part, depth + 1, descendants) for part in values)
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
    if (not isinstance(value, str) or not value or len(value) > 2048 or suspicious_text(value)
            or _CREDENTIAL.search(value) or any(c.isspace() or unicodedata.category(c).startswith("C") for c in value)):
        return None
    try:
        decoded = unquote(unquote(value))
        if "\\" in decoded or any(ord(c) < 32 or ord(c) == 127 for c in decoded):
            return None
        parsed = urlsplit(value)
        _ = parsed.port  # force validation of malformed/out-of-range ports
        if (parsed.scheme.lower() in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password
                and "%" not in parsed.netloc and not parsed.netloc.endswith(":")):
            return value
    except ValueError:
        pass
    return None


def claim_sources(claim, kind, item_id, evidence):
    """Resolve only unique, correctly namespaced, item-scoped citation records."""
    try:
        if not claim.claim_id.startswith(f"{kind}:{quote(item_id, safe='')}:") or unsafe_payload(claim.text):
            return ()
        by_id = {}
        for source in evidence:
            if source.evidence_id in by_id:
                return ()  # ambiguous IDs must never silently overwrite evidence
            if source.evidence_id != f"{source.kind}:{quote(source.item_id, safe='')}" or unsafe_payload(source.fields):
                continue
            by_id[source.evidence_id] = source
        if not claim.evidence_ids or len(claim.evidence_ids) > 20:
            return ()
        resolved = [by_id[key] for key in claim.evidence_ids]
        allowed = {f"{kind}_result", "job_posting" if kind == "job" else "course_catalog"}
        own = [source for source in resolved if source.kind in allowed and source.item_id == item_id]
        if not own or any(source not in own and source.kind not in {"profile", "skill_gap"} for source in resolved):
            return ()
        return tuple(resolved)
    except (AttributeError, KeyError, TypeError, ValueError):
        return ()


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
    if len(response["items"]) != len(items):
        raise ValueError("unexpected number of provider items")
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
        if (not isinstance(ids, list) or not ids or len(ids) > len(allowed) or any(not isinstance(c, str) for c in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= allowed
                or expected[key].claims[0].claim_id not in ids):
            raise ValueError("unsupported claims")
        selections[key] = tuple(ids)
    if set(selections) != set(expected):
        raise ValueError("missing explanation items")
    return selections
