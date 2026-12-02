"""Bounded validation shared by existing M3 entry points; no authentication policy."""

import math
import hashlib
import json
from dataclasses import asdict
from numbers import Real

from skillpath.profile import Profile

MAX_TEXT = 20000
MAX_SKILLS = 400
MAX_RECORDS = 200
MAX_MESSAGE = 65536
MAX_FEEDBACK = 200


def text(value, label, maximum, *, optional=False, nonempty=False):
    if optional and value is None:
        return
    if not isinstance(value, str) or len(value) > maximum or "\x00" in value or (nonempty and not value.strip()):
        raise ValueError(f"{label} must be bounded text" + (" or None" if optional else ""))


def identifier(value, label="identifier"):
    text(value, label, 256, nonempty=True)


def validate_profile(profile):
    """Allow incomplete drafts, reject malformed/oversized fields without echoing values."""
    if not isinstance(profile, Profile):
        raise ValueError("profile must be a Profile")
    text(profile.text, "profile text", MAX_TEXT)
    for value, label, size in ((profile.title, "title", 150), (profile.target_role, "target role", 128),
                               (profile.highest_degree, "degree", 80)):
        text(value, label, size, optional=True)
    if profile.profile_id is not None:
        identifier(profile.profile_id, "profile ID")
    if not isinstance(profile.skills, list) or len(profile.skills) > MAX_SKILLS:
        raise ValueError("skills must be a bounded list")
    for skill in profile.skills:
        text(skill, "skill", 150, nonempty=True)
    if not isinstance(profile.skill_levels, dict) or len(profile.skill_levels) > MAX_SKILLS:
        raise ValueError("skill levels must be a bounded mapping")
    for skill, level in profile.skill_levels.items():
        text(skill, "skill", 150, nonempty=True)
        if not isinstance(level, str) or level.lower() not in {"beginner", "intermediate", "advanced"}:
            raise ValueError("invalid skill level")
    years = profile.years_experience
    if years is not None:
        if not isinstance(years, Real) or isinstance(years, bool) or not 0 <= years <= 60:
            raise ValueError("experience must be a finite number from 0 to 60")
        if not math.isfinite(years):
            raise ValueError("experience must be a finite number from 0 to 60")
    return profile


def validate_options(*, k, weeks, n_gaps=8, per_skill=3):
    for name, value, maximum in (("k", k, 50), ("n_gaps", n_gaps, 20), ("per_skill", per_skill, 5)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer from 1 through {maximum}")
    if type(weeks) is not int or not 4 <= weeks <= 8:
        raise ValueError("weeks must be an integer from 4 through 8")


def validate_feedback(feedback):
    if not isinstance(feedback, dict) or len(feedback) > MAX_FEEDBACK:
        raise ValueError("feedback exceeds the supported bound")
    for key, value in feedback.items():
        identifier(key, "job ID")
        if type(value) is not int or value not in {-1, 1}:
            raise ValueError("feedback must contain integer thumbs")
    return feedback


def profile_feedback_signature(profile, feedback):
    payload = {"profile": asdict(profile), "feedback": feedback}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
