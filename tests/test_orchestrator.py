"""Real LangGraph + M2/M3 APIs over small fixtures; no production model/index load."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from skillpath.agents import CareerOrchestrator, CareerTools
from skillpath.agents.tools import find_courses, recommend_jobs
from skillpath.learning import LearningRoadmap
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.recsys import hybrid, rules, skill_gap
from skillpath.recsys.courses import OUT_COLUMNS, recommend_courses


@pytest.fixture
def tools(monkeypatch, toy_jobs):
    monkeypatch.setattr(hybrid, "load_jobs", lambda: toy_jobs)
    monkeypatch.setattr(skill_gap, "load_jobs", lambda: toy_jobs)
    monkeypatch.setattr(rules, "related_skills", lambda *a, **kw: pd.DataFrame({"skill": []}))
    skill_gap.role_requirements.cache_clear()

    class Fixed:
        job_vectors = np.eye(len(toy_jobs), dtype=np.float32)

        def scores(self, profile):
            return np.array([0.2, 0.5, 0.1, 0.4])

    recommender = hybrid.HybridRecommender(Fixed(), Fixed())
    catalog = pd.DataFrame({
        "course_id": ["sql", "spark", "airflow"], "title": ["SQL", "Apache Spark", "Apache Airflow"],
        "provider": ["Fixture"] * 3, "difficulty": ["Beginner"] * 3,
        "rating": [None, 4.5, 4.7], "url": [None, "https://example.org/spark", None],
        "skill_set": [{"SQL"}, {"Apache Spark"}, {"Apache Airflow"}],
    })
    yield CareerTools(jobs=Mock(wraps=recommender.recommend), courses=Mock(side_effect=lambda gaps, **kw:
                      recommend_courses(gaps, courses=catalog, semantic_fallback=False, **kw)))
    skill_gap.role_requirements.cache_clear()


@pytest.fixture
def profile():
    return Profile(skills=["Python"], target_role="Data Engineer")


def agents(result):
    return [e.agent for e in result.trace if e.tool is None and e.status == "started"]


def test_complete_real_graph_with_actual_m2_and_roadmap_apis(tools, profile):
    result = CareerOrchestrator(tools=tools).run(profile, weeks=4, k=2)
    assert result.status == "completed"
    assert len(result.jobs) == 2 and result.gaps and result.courses
    assert isinstance(result.roadmap, LearningRoadmap)
    assert len(result.roadmap.weeks) == 4
    assert {g["skill"] for g in result.gaps} <= {t.skill for w in result.roadmap.weeks for t in w.topics}
    assert agents(result) == ["profile", "job_market", "learning", "explainer"]
    executed = [e.tool for e in result.trace if e.tool and e.status == "completed"]
    assert executed == ["normalize_skills", "hybrid.recommend", "prioritized_gaps", "recommend_courses", "generate_roadmap",
                        "explain_recommendations"]
    assert not result.issues and not result.clarifications
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("weeks", [4, 8])
def test_requested_roadmap_duration(tools, profile, weeks):
    assert len(CareerOrchestrator(tools=tools).run(profile, weeks=weeks).roadmap.weeks) == weeks


@pytest.mark.parametrize("profile", [None, {}, Profile(), Profile(skills=["Python"]),
    Profile(skills=[], target_role="Data Engineer"), Profile(skills=["unknown skill"], target_role="Data Engineer"),
    Profile(skills="Python", target_role="Data Engineer"), Profile(skills=[None], target_role="Data Engineer"),
    Profile(skills=["Python"], target_role="Astronaut"),
    Profile(skills=["Python"], target_role="Data Engineer", skill_levels={"Python": "expert"}),
    Profile(skills=["Python"], target_role="Data Engineer", text=None)])
def test_missing_or_invalid_profile_stops_for_clarification(tools, profile):
    result = CareerOrchestrator(tools=tools).run(profile)
    assert result.status == "clarification_required" and result.clarifications
    assert agents(result) == ["profile"]
    tools.jobs.assert_not_called()
    tools.courses.assert_not_called()


def test_resume_skill_extraction_uses_existing_parser_without_inventing_role(tools):
    original = Profile(text="Experienced Python engineer building SQL pipelines.", target_role="Data Engineer")
    result = CareerOrchestrator(tools=tools).run(original)
    assert result.status == "completed"
    assert {"Python", "SQL"} <= set(result.profile.skills)
    assert not original.skills
    assert "parse_resume" in [e.tool for e in result.trace if e.status == "completed"]
    missing_role = CareerOrchestrator(tools=tools).run(Profile(text="DATA ENGINEER\nPython SQL"))
    assert missing_role.status == "clarification_required"
    assert not any(e.tool == "parse_resume" for e in missing_role.trace)


def test_aliases_levels_and_explicit_target_override_do_not_mutate_profile(tools):
    original = Profile(skills=["python", "Python", "k8s", "unknown"], target_role="Data Engineer",
                       skill_levels={"python": "Beginner"})
    result = CareerOrchestrator(tools=tools).run(original, target_role="Cloud/DevOps Engineer")
    assert result.profile.skills == ["Python", "Kubernetes"]
    assert result.profile.skill_levels == {"Python": "beginner"}
    assert result.profile.target_role == "Cloud/DevOps Engineer"
    assert original.skills == ["python", "Python", "k8s", "unknown"]
    assert original.target_role == "Data Engineer"
    assert any("outside the existing taxonomy" in w for w in result.warnings)


def test_actual_memory_reloads_profile_and_feedback_drives_actual_hybrid(tmp_path, tools, profile):
    store = MemoryStore(tmp_path / "memory.db")
    saved = store.save_profile(profile)
    other = store.save_profile(replace(profile, skills=["React"]))
    store.set_job_feedback(saved.profile_id, "j1", -1)
    store.set_job_feedback(saved.profile_id, "j2", 1)
    store.set_job_feedback(other.profile_id, "j2", -1)
    session = store.create_session(saved.profile_id)
    store.add_message(saved.profile_id, session.session_id, "user", "Existing history")
    runner = CareerOrchestrator(tools=tools, memory=MemoryStore(store.db_path))
    result = runner.run(profile_id=saved.profile_id)
    assert result.status == "completed"
    assert result.profile.profile_id == saved.profile_id
    assert result.feedback == {"j1": -1, "j2": 1}
    assert "j1" not in [j["job_id"] for j in result.jobs]
    assert tools.jobs.call_args.kwargs["feedback"] == result.feedback
    assert [e.tool for e in result.trace if e.tool and e.status == "completed"][:3] == [
        "MemoryStore.get_profile", "normalize_skills", "MemoryStore.get_job_feedback"]
    assert store.get_profile(saved.profile_id) == saved
    assert store.list_sessions(saved.profile_id) == [session]
    assert len(store.get_messages(saved.profile_id, session.session_id)) == 1


def test_anonymous_profile_does_not_auto_persist(tmp_path, tools, profile):
    store = MemoryStore(tmp_path / "memory.db")
    result = CareerOrchestrator(tools=tools, memory=store).run(profile)
    assert result.status == "completed" and result.profile.profile_id is None
    assert store.list_profiles() == []


def test_missing_store_unknown_id_and_conflicting_identity(tmp_path, tools, profile):
    assert CareerOrchestrator(tools=tools).run(profile_id="unknown").status == "clarification_required"
    store = MemoryStore(tmp_path / "memory.db")
    assert CareerOrchestrator(tools=tools, memory=store).run(profile_id="unknown").status == "clarification_required"
    result = CareerOrchestrator(tools=tools, memory=store).run(profile, profile_id="different")
    assert result.status == "clarification_required"
    tools.jobs.assert_not_called()


def test_profile_read_failure_is_structured(tools):
    store = Mock(spec=MemoryStore)
    store.get_profile.side_effect = OSError("private path and secret must not reach trace")
    result = CareerOrchestrator(tools=tools, memory=store).run(profile_id="p1")
    assert result.status == "failed" and result.issues[0].tool == "MemoryStore.get_profile"
    assert "private path" not in json.dumps(result.to_dict())
    tools.jobs.assert_not_called()


@pytest.mark.parametrize("tool", ["parse_profile", "taxonomy"])
def test_profile_tool_failure_stops_graph_without_retry(tools, profile, tool):
    function = Mock(side_effect=RuntimeError("private tool error"))
    original = replace(profile, skills=[], text="Python") if tool == "parse_profile" else profile
    result = CareerOrchestrator(tools=replace(tools, **{tool: function})).run(original)
    assert result.status == "failed" and agents(result) == ["profile"]
    assert result.issues and "private tool error" not in json.dumps(result.to_dict())
    function.assert_called_once()
    tools.jobs.assert_not_called()


def test_feedback_failure_withholds_jobs_but_preserves_learning(tools, profile):
    store = Mock(spec=MemoryStore)
    store.get_job_feedback.side_effect = OSError("database locked")
    result = CareerOrchestrator(tools=tools, memory=store).run(replace(profile, profile_id="p1"))
    assert result.status == "partial" and not result.jobs
    assert result.gaps and result.roadmap
    tools.jobs.assert_not_called()
    store.get_job_feedback.assert_called_once_with("p1")


@pytest.mark.parametrize("exception", [FileNotFoundError("jobs missing"), RuntimeError("inference failed")])
def test_job_failure_preserves_gaps_and_roadmap_without_retry(tools, profile, exception):
    tools.jobs.side_effect = exception
    result = CareerOrchestrator(tools=tools).run(profile)
    assert result.status == "partial" and not result.jobs
    assert result.gaps and result.roadmap
    assert result.issues[0].tool == "hybrid.recommend"
    assert result.issues[0].code == ("unavailable" if isinstance(exception, FileNotFoundError) else "tool_failed")
    tools.jobs.assert_called_once()


def test_gap_failure_preserves_jobs_and_stops_learning(tools, profile):
    gaps = Mock(side_effect=FileNotFoundError("jobs missing"))
    result = CareerOrchestrator(tools=replace(tools, gaps=gaps)).run(profile)
    assert result.status == "partial" and result.jobs
    assert not result.gaps and result.roadmap is None
    assert agents(result) == ["profile", "job_market", "explainer"]
    tools.courses.assert_not_called()
    gaps.assert_called_once()


def test_both_market_tools_fail_returns_failed(tools, profile):
    tools.jobs.side_effect = FileNotFoundError()
    result = CareerOrchestrator(tools=replace(tools, gaps=Mock(side_effect=FileNotFoundError()))).run(profile)
    assert result.status == "failed" and len(result.issues) == 2
    assert result.roadmap is None


def test_course_failure_returns_gap_only_roadmap_and_structured_issue(tools, profile):
    tools.courses.side_effect = RuntimeError("course retrieval failed")
    result = CareerOrchestrator(tools=tools).run(profile)
    assert result.status == "partial" and result.jobs and result.gaps
    assert not result.courses and result.roadmap and not result.roadmap.courses
    assert {g["skill"] for g in result.gaps} <= {t.skill for w in result.roadmap.weeks for t in w.topics}
    assert result.issues[0].tool == "recommend_courses"
    tools.courses.assert_called_once()


def test_roadmap_failure_keeps_recommendations(tools, profile):
    roadmap = Mock(side_effect=ValueError("unfit prerequisite chain"))
    result = CareerOrchestrator(tools=replace(tools, roadmap=roadmap)).run(profile)
    assert result.status == "partial" and result.jobs and result.courses
    assert result.roadmap is None and result.issues[0].tool == "generate_roadmap"
    roadmap.assert_called_once()


@pytest.mark.parametrize("tool", ["jobs", "gaps", "courses", "roadmap"])
def test_malformed_tool_outputs_are_reported(tools, profile, tool):
    result = CareerOrchestrator(tools=replace(tools, **{tool: Mock(return_value=None)})).run(profile)
    assert result.status == "partial"
    assert any(issue.code == "tool_failed" for issue in result.issues)


def test_no_gaps_skips_catalog_and_returns_existing_empty_roadmap_contract(tools, profile):
    result = CareerOrchestrator(tools=replace(tools, gaps=lambda *a, **kw:
                                pd.DataFrame(columns=["skill", "status", "priority"]))).run(profile)
    assert result.status == "completed" and not result.gaps and not result.courses
    assert result.roadmap is not None and not result.roadmap.weeks
    tools.courses.assert_not_called()


def test_no_catalog_coverage_is_not_an_execution_failure(tools, profile):
    tools.courses.side_effect = lambda *a, **kw: pd.DataFrame(columns=OUT_COLUMNS)
    result = CareerOrchestrator(tools=tools).run(profile)
    assert result.status == "completed" and not result.courses
    assert result.roadmap and any("No matching course" in w for w in result.warnings)


def test_reused_graph_has_fresh_bounded_state(tools, profile):
    runner = CareerOrchestrator(tools=tools)
    first = runner.run(profile)
    second = runner.run(profile)
    assert first.to_dict() == second.to_dict()
    assert len(first.trace) < 20 and agents(first) == ["profile", "job_market", "learning", "explainer"]
    missing = runner.run()
    assert not missing.jobs and not missing.gaps and not missing.feedback
    assert len(missing.trace) == 2
    graph = runner.graph.get_graph()
    assert {"profile_agent", "job_market_agent", "learning_agent"} <= set(graph.nodes)
    assert all(edge.source != edge.target for edge in graph.edges)


@pytest.mark.parametrize("options", [{"weeks": 3}, {"weeks": 9}, {"weeks": True}, {"k": 0},
                                     {"n_gaps": -1}, {"per_skill": 1.5}])
def test_invalid_options_fail_before_tools(tools, profile, options):
    with pytest.raises(ValueError):
        CareerOrchestrator(tools=tools).run(profile, **options)
    tools.jobs.assert_not_called()


def test_default_job_adapter_refuses_missing_artifacts_without_creating_them(monkeypatch, tmp_path, profile):
    from skillpath import config
    from skillpath.recsys import tfidf
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(tfidf, "CACHE", tmp_path / "models" / "tfidf.joblib")
    with pytest.raises(FileNotFoundError):
        recommend_jobs(profile, k=2, feedback={})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("matching", [False, True])
def test_default_job_adapter_checks_corpus_before_loading(monkeypatch, tmp_path, profile, toy_jobs, matching):
    import joblib
    from skillpath import config
    from skillpath.recsys import base, tfidf
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path)
    cache = tmp_path / "tfidf.joblib"
    monkeypatch.setattr(tfidf, "CACHE", cache)
    monkeypatch.setattr(base, "load_jobs", lambda: toy_jobs)
    (tmp_path / "chroma.sqlite3").touch()
    joblib.dump({"job_ids": toy_jobs["job_id"].tolist() if matching else ["outdated"]}, cache)
    recommender = Mock()
    loader = Mock(return_value=recommender)
    monkeypatch.setattr(hybrid.HybridRecommender, "load", loader)
    if matching:
        assert recommend_jobs(profile, k=2, feedback={"j1": -1}) is recommender.recommend.return_value
        recommender.recommend.assert_called_once_with(profile, k=2, feedback={"j1": -1})
    else:
        with pytest.raises(FileNotFoundError, match="does not match"):
            recommend_jobs(profile, k=2, feedback={})
        loader.assert_not_called()


def test_default_course_adapter_explicitly_disables_semantic_fallback(monkeypatch):
    from skillpath.recsys import courses
    function = Mock(return_value=pd.DataFrame(columns=OUT_COLUMNS))
    monkeypatch.setattr(courses, "recommend_courses", function)
    gaps = pd.DataFrame(columns=["skill", "status", "priority"])
    find_courses(gaps, per_skill=2)
    function.assert_called_once_with(gaps, per_skill=2, semantic_fallback=False)
