"""Bounded natural-language commands; no LLM, implicit identity, or saved edits."""

import re
from dataclasses import dataclass

from skillpath.data.roles import ROLE_FAMILIES


@dataclass(frozen=True)
class CareerRequest:
    intent: str
    target_role: str | None = None


def parse_request(request: str) -> CareerRequest:
    if not isinstance(request, str) or not request.strip() or len(request) > 2000 or "\x00" in request:
        raise ValueError("Provide a career command of 1–2,000 characters.")
    command = request.strip().rstrip("?.!").strip()
    if command.casefold() == "recommend jobs":
        return CareerRequest("jobs")
    if command.casefold() == "make me a roadmap":
        return CareerRequest("roadmap")
    missing = re.fullmatch(r"what am i missing for (.+)", command, re.I)
    if missing:
        roles = {name.casefold(): name for name, _ in ROLE_FAMILIES}
        role = roles.get(missing[1].strip().casefold())
        if role is None:
            raise ValueError("Select a supported target role for the skill-gap request.")
        return CareerRequest("gaps", role)
    raise ValueError("Use 'recommend jobs', 'what am I missing for <supported role>', or 'make me a roadmap'.")
