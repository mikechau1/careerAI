"""Validate user-supplied information and preserve persisted profile identity."""

from dataclasses import replace

from skillpath.agents.state import AgentRun, WorkflowState
from skillpath.agents.tools import CareerTools
from skillpath.data.roles import ROLE_FAMILIES
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.validation import validate_profile


def profile_agent(state: WorkflowState, *, tools: CareerTools, memory: MemoryStore | None) -> dict:
    run = AgentRun(state, "profile")
    profile, requested_id = state.get("profile"), state.get("profile_id")
    questions = []

    def clarify(message):
        questions.append(message)
        return run.finish("clarification_required", status="clarification_required", clarifications=questions,
                          profile=profile if isinstance(profile, Profile) else None)

    if requested_id is not None and (not isinstance(requested_id, str) or not requested_id.strip()):
        return clarify("Provide a nonempty persisted profile ID.")
    if profile is not None and not isinstance(profile, Profile):
        return clarify("Provide a skillpath.profile.Profile object or a stored profile ID.")
    if profile is not None and requested_id is not None and profile.profile_id != requested_id:
        return clarify("The supplied profile and requested profile ID differ; select one identity.")
    if profile is None and requested_id is not None:
        if memory is None:
            return clarify("Configure MemoryStore to retrieve this profile, or supply a Profile.")
        profile = run.call("MemoryStore.get_profile", memory.get_profile, requested_id)
        if run.issues:
            return run.finish("failed", status="failed")
        if profile is None:
            return clarify("No stored profile was found; provide a profile or select an existing ID.")
    if profile is None:
        return clarify("Provide a profile with skills or resume text and a target role.")
    if not isinstance(profile, Profile):
        return clarify("The retrieved profile is invalid; provide a valid Profile.")
    try:
        validate_profile(profile)
    except ValueError as error:
        return clarify(str(error))
    if profile.profile_id is not None and (not isinstance(profile.profile_id, str) or not profile.profile_id.strip()):
        return clarify("Provide a valid persisted profile ID or leave it unset.")
    role = state.get("target_role") if state.get("target_role") is not None else profile.target_role
    if not isinstance(role, str) or role not in {name for name, _ in ROLE_FAMILIES}:
        return clarify("Select a supported target role: " + ", ".join(name for name, _ in ROLE_FAMILIES) + ".")
    if not isinstance(profile.text, str):
        return clarify("Resume/profile text must be a string.")
    if not isinstance(profile.skills, list) or any(not isinstance(s, str) or not s.strip() for s in profile.skills):
        return clarify("Provide skills as a list of nonempty skill names.")
    if not isinstance(profile.skill_levels, dict) or any(
        not isinstance(s, str) or not isinstance(level, str) or level.lower() not in {"beginner", "intermediate", "advanced"}
        for s, level in profile.skill_levels.items()
    ):
        return clarify("Skill levels must map skill names to beginner, intermediate, or advanced.")
    skills = list(profile.skills)
    if not skills and profile.text.strip():
        parsed = run.call("parse_resume", tools.parse_profile, profile.text, target_role=role)
        if not isinstance(parsed, Profile):
            if not run.issues:
                return clarify("Resume parsing returned no valid profile; provide your skills explicitly.")
            return run.finish("failed", status="failed")
        skills = parsed.skills
    if not skills:
        return clarify("Provide your skills or resume text containing recognizable skills.")

    def normalize():
        tax = tools.taxonomy()
        normalized = tax.normalize_list(skills)
        levels = {tax.normalize(s): level.lower() for s, level in profile.skill_levels.items() if tax.normalize(s)}
        unknown = any(tax.normalize(s) is None for s in skills)
        return normalized, levels, unknown

    normalized = run.call("normalize_skills", normalize)
    if normalized is None:
        return run.finish("failed", status="failed")
    skills, levels, unknown = normalized
    if not skills:
        return clarify("No supplied skills match the project taxonomy; confirm your technical skills.")
    if unknown:
        run.warnings.append("Some supplied skills are outside the existing taxonomy and were excluded; confirm the profile.")
    validated = replace(profile, skills=skills, target_role=role, skill_levels=levels)
    return run.finish("completed", profile=validated, profile_id=validated.profile_id,
                      status="ready", clarifications=[])
