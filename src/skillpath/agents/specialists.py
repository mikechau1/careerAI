"""Expose three specialists as LangChain tools callable by the LangGraph host."""

from langchain_core.tools import StructuredTool

from skillpath.agents.capabilities import JobMarketTools, LearningTools, ProfileTools
from skillpath.agents.job_market_agent import job_market_agent
from skillpath.agents.learning_agent import learning_agent
from skillpath.agents.profile_agent import profile_agent


def _specialist(name, agent, capabilities, description):
    def execute(state: dict) -> dict:
        return agent(state, tools=capabilities)

    return StructuredTool.from_function(
        execute, name=name, description=description,
        args_schema={"type": "object", "properties": {"state": {"type": "object"}},
                     "required": ["state"], "additionalProperties": False},
    )


def specialist_tools(tools, memory=None):
    """Construct disjoint registries; specialists never receive CareerTools/MemoryStore."""
    return {
        "profile_agent": _specialist("profile_agent", profile_agent,
            ProfileTools(tools.parse_profile, tools.taxonomy, memory.get_profile if memory is not None else None),
            "Validate the explicitly supplied profile and normalize its skills."),
        "job_market_agent": _specialist("job_market_agent", job_market_agent,
            JobMarketTools(tools.jobs, tools.gaps, memory.get_job_feedback if memory is not None else None),
            "Retrieve ranked jobs and skill gaps for the validated profile."),
        "learning_agent": _specialist("learning_agent", learning_agent,
            LearningTools(tools.courses, tools.roadmap),
            "Find catalog courses and generate a roadmap from existing skill gaps."),
    }
