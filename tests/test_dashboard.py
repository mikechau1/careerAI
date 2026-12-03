"""Dashboard tests use temporary SQLite and fixture tools, never production data."""

from dataclasses import replace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from skillpath.agents import CareerOrchestrator, CareerTools
from skillpath.agents.explanation_models import ExplanationBundle, GroundedClaim, RecommendationExplanation
from skillpath.agents.state import WorkflowResult
from skillpath.config import ROOT_DIR
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.recsys import base, hybrid, rules, skill_gap, courses
from skillpath.ui import dashboard
from skillpath.ui.presentation import gap_figure, gap_table, markdown_text, render_explanation, render_results, supplied_link
from skillpath.ui.services import DashboardError, DashboardService, profile_from_form, profile_signature


APP = ROOT_DIR / "src" / "skillpath" / "ui" / "app.py"


def empty_result(profile=None, status="completed", **kwargs):
    return WorkflowResult(status=status, profile=profile, jobs=[], gaps=[], courses=[], roadmap=None,
                          feedback={}, clarifications=(), warnings=(), issues=(), trace=(), **kwargs)


# The results have their own tab row inside the top-level "Matches" / "Career assistant" tabs
RESULT_TABS = ["Jobs", "Skill gaps", "Courses", "Learning roadmap"]


def result_tabs(app):
    return [tab.label for tab in app.tabs if tab.label in RESULT_TABS]


def click(app, label):
    next(button for button in app.button if button.label == label).click()
    return app.run()


@pytest.fixture
def service(tmp_path, monkeypatch, toy_jobs):
    monkeypatch.setattr(base, "load_jobs", lambda: toy_jobs)
    monkeypatch.setattr(hybrid, "load_jobs", lambda: toy_jobs)
    monkeypatch.setattr(skill_gap, "load_jobs", lambda: toy_jobs)
    monkeypatch.setattr(rules, "related_skills", lambda *a, **kw: pd.DataFrame({"skill": []}))
    skill_gap.role_requirements.cache_clear()

    class Fixed:
        job_vectors = np.eye(len(toy_jobs), dtype=np.float32)

        def scores(self, profile):
            return np.array([0.2, 0.5, 0.1, 0.4])

    recommender = hybrid.HybridRecommender(Fixed(), Fixed())
    catalog = pd.DataFrame({"course_id": ["sql"], "title": ["SQL foundations"], "provider": ["Fixture University"],
        "difficulty": ["Beginner"], "rating": [4.5], "url": ["https://example.org/sql"],
        "skills": [["SQL"]], "skill_set": [{"SQL"}], "description": ["SQL queries and joins"]})
    monkeypatch.setattr(courses, "load_courses", lambda: catalog.copy(deep=True))
    tools = CareerTools(jobs=recommender.recommend)
    factory = Mock(side_effect=lambda **kw: CareerOrchestrator(tools=tools, **kw))
    instance = DashboardService(db_path=tmp_path / "memory.db", runner_factory=factory)
    monkeypatch.setattr(dashboard, "create_service", lambda: instance)
    monkeypatch.setattr(dashboard, "artifact_status", lambda: [{"Artifact": "Fixture-only tests", "Present": False}])
    yield instance
    skill_gap.role_requirements.cache_clear()


def fill_profile(app):
    app.multiselect(key="edit_skills").set_value(["Python"])
    app.selectbox(key="edit_role").select("Data Engineer")
    app.text_input(key="edit_title").input("Pipeline engineer")
    app.text_area(key="edit_context").input("Experience with Python; interested in data pipelines.")
    return app


def test_profile_form_preserves_existing_schema_identity_and_levels():
    previous = Profile(profile_id="p1", skills=["SQL", "Python"], skill_levels={"SQL": "beginner"})
    saved = profile_from_form(skills=["SQL", "SQL"], context=" Interested in analytics ", target_role="Data Analyst",
                              title=" Analyst ", years=2.5, degree="Bachelor's", previous=previous)
    assert saved.profile_id == "p1" and saved.skills == ["SQL"]
    assert saved.skill_levels == {"SQL": "beginner"}
    assert saved.text == "Interested in analytics" and saved.years_experience == 2.5
    assert previous.skills == ["SQL", "Python"]


@pytest.mark.parametrize("changes", [{"target_role": None}, {"skills": [], "context": ""}, {"years": -1},
    {"years": float("nan")}, {"years": True}, {"context": "x" * 20001}, {"skills": [None]}])
def test_invalid_form_input_is_actionable(changes):
    values = {"skills": ["Python"], "context": "Interested in pipelines", "target_role": "Data Engineer", **changes}
    with pytest.raises(DashboardError):
        profile_from_form(**values)


def test_profile_signatures_isolate_identity_and_settings():
    profile = Profile(profile_id="p1", skills=["Python"])
    signature = profile_signature(profile, k=10, weeks=6, use_llm=False)
    assert signature != profile_signature(replace(profile, profile_id="p2"), k=10, weeks=6, use_llm=False)
    assert signature != profile_signature(profile, k=5, weeks=6, use_llm=False)


def test_read_only_startup_does_not_create_database(tmp_path):
    service = DashboardService(db_path=tmp_path / "new" / "memory.db")
    assert service.list_profiles() == []
    assert list(tmp_path.iterdir()) == []


def test_profile_and_feedback_persist_through_service_recreation(tmp_path):
    path = tmp_path / "memory.db"
    first = DashboardService(db_path=path)
    profile = first.save_profile(Profile(skills=["Python"], target_role="Data Engineer"))
    first.set_feedback(profile.profile_id, "j1", 1)
    second = DashboardService(db_path=path)
    assert second.load_profile(profile.profile_id) == profile
    second.set_feedback(profile.profile_id, "j1", -1)
    assert MemoryStore(path).get_job_feedback(profile.profile_id) == {"j1": -1}
    second.set_feedback(profile.profile_id, "j1", None)
    assert MemoryStore(path).get_job_feedback(profile.profile_id) == {}


def test_runner_receives_existing_memory_and_saved_profile_id(tmp_path):
    result = empty_result()
    factory = Mock(return_value=Mock(run=Mock(return_value=result)))
    service = DashboardService(db_path=tmp_path / "memory.db", runner_factory=factory)
    saved = service.save_profile(Profile(skills=["Python"], target_role="Data Engineer"))
    assert service.recommend(saved.profile_id, k=5, weeks=4) is result
    factory.return_value.run.assert_called_once_with(profile_id=saved.profile_id, k=5, weeks=4)
    assert isinstance(factory.call_args.kwargs["memory"], MemoryStore)
    assert factory.call_args.kwargs["explainer"].provider is None
    service.recommend(saved.profile_id)
    factory.assert_called_once()


def test_service_errors_do_not_expose_raw_details(tmp_path):
    factory = Mock(side_effect=RuntimeError("private path and API credential"))
    service = DashboardService(db_path=tmp_path / "memory.db", runner_factory=factory)
    saved = service.save_profile(Profile())
    with pytest.raises(DashboardError) as error:
        service.recommend(saved.profile_id)
    assert "private path" not in str(error.value)
    with pytest.raises(DashboardError):
        service.load_profile("unknown")


def test_resume_import_reuses_existing_parser_without_writing_upload(tmp_path):
    service = DashboardService(db_path=tmp_path / "memory.db")
    profile = service.import_resume(b"Data engineer\nPython SQL\n3 years of experience", "resume.txt",
                                    previous=Profile(profile_id="p1", target_role="Data Engineer"))
    assert profile.profile_id == "p1" and {"Python", "SQL"} <= set(profile.skills)
    assert profile.years_experience == 3.0
    assert list(tmp_path.iterdir()) == []
    for data, filename in [(b"", "empty.txt"), (b"bad", "resume.exe"), (b"x" * (5 * 1024 * 1024 + 1), "big.txt")]:
        with pytest.raises(DashboardError):
            service.import_resume(data, filename)


def test_gap_transform_and_plot_reject_nonfinite_values_and_escape_labels():
    gaps = [{"skill": "<b>SQL</b>", "status": "Missing", "priority": 0.7},
            {"skill": "Python", "status": "Improve", "priority": float("nan")}]
    assert len(gap_table(gaps)) == 1
    figure = gap_figure(gaps)
    assert figure.data[0].y == ("&lt;b&gt;SQL&lt;/b&gt;",)
    assert figure.data[0].x == (0.7,)
    assert gap_figure([]) is None


def test_links_are_never_invented_and_unsafe_links_are_not_rendered():
    ui = Mock()
    for value in (None, "javascript:alert(1)", "file:///secret", "//example.org"):
        supplied_link(value, ui=ui)
    ui.link_button.assert_not_called()
    supplied_link("https://example.org/sql", ui=ui)
    ui.link_button.assert_called_once_with("Open supplied course/source link", "https://example.org/sql")


def test_status_strings_escape_html_and_markdown_images():
    escaped = markdown_text("<script>alert(1)</script> ![image](https://example.org)")
    assert "<script>" not in escaped and "![image](" not in escaped


def test_untrusted_job_content_is_rendered_as_plain_text():
    content = '<img src="https://example.org/pixel"> ![image](https://example.org/pixel)'
    result = replace(empty_result(), jobs=[{"job_id": "j1", "title": content, "company": content, "score": 1.2}])
    ui = MagicMock()
    ui.columns.return_value = [MagicMock() for _ in range(3)]
    ui.tabs.return_value = [MagicMock() for _ in range(4)]
    render_results(result, ui=ui)
    assert any(content in call.args[0] for call in ui.text.call_args_list)
    ui.markdown.assert_not_called()
    ui.html.assert_not_called()


def test_claims_with_missing_evidence_are_not_rendered():
    claim = GroundedClaim("c1", "Unsupported private claim", ("missing",))
    item = RecommendationExplanation("job", "j1", "Job", "deterministic", (claim,), ())
    bundle = ExplanationBundle("completed", (item,), (), (), "not_configured")
    ui = MagicMock()
    render_explanation(bundle, "job", "j1", ui=ui)
    assert all(call.args != ("Unsupported private claim",) for call in ui.text.call_args_list)
    ui.warning.assert_called_once()


@pytest.mark.parametrize("status", ["failed", "partial", "completed", "clarification_required"])
def test_rendering_empty_and_error_states(status):
    ui = MagicMock()
    ui.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
    ui.tabs.return_value = [MagicMock() for _ in range(4)]
    render_results(empty_result(status=status), ui=ui)
    if status == "failed":
        ui.error.assert_called_once()
    elif status == "partial":
        ui.warning.assert_called_once()
    elif status == "completed":
        ui.success.assert_called_once()


def test_app_startup_smoke_without_datasets_or_database(service):
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "SkillPath AI"
    assert not service.db_path.exists()
    assert any("artifacts are missing" in message.value for message in app.info)


def test_default_entrypoint_startup_smoke_uses_no_database(tmp_path, monkeypatch):
    from skillpath.ui import services
    monkeypatch.setattr(services, "DB_PATH", tmp_path / "smoke.db")
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "SkillPath AI"
    assert list(tmp_path.iterdir()) == []


def test_app_save_load_and_clear_profiles_across_reruns(service):
    app = fill_profile(AppTest.from_file(str(APP), default_timeout=15).run())
    app = click(app, "Save profile")
    assert not app.exception
    saved = service.list_profiles()[0]
    assert saved.text == "Experience with Python; interested in data pipelines."
    app.run()
    assert app.multiselect(key="edit_skills").value == ["Python"]
    app = click(app, "New profile")
    assert app.multiselect(key="edit_skills").value == []
    app.selectbox(key="saved_profile_selection").select(saved.profile_id).run()
    app = click(app, "Load profile")
    assert not app.exception
    assert app.multiselect(key="edit_skills").value == ["Python"]
    assert app.text_area(key="edit_context").value == saved.text


def test_app_deletes_a_profile_picked_in_the_dropdown_without_loading_it(service):
    kept = service.save_profile(Profile(skills=["Python"], title="Kept profile", target_role="Data Engineer"))
    doomed = service.save_profile(Profile(skills=["SQL"], title="Old profile", target_role="Data Analyst"))
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.selectbox(key="saved_profile_selection").select(kept.profile_id).run()
    app = click(app, "Load profile")
    assert app.multiselect(key="edit_skills").value == ["Python"]

    # Pick another profile but don't load it: it can still be deleted, and the open profile stays.
    app.selectbox(key="saved_profile_selection").select(doomed.profile_id).run()
    assert "Delete a profile" in [e.label for e in app.sidebar.expander]
    assert next(b for b in app.button if b.key == "delete_profile").disabled  # needs the confirm box first
    app.checkbox(key=f"confirm_delete_{doomed.profile_id}").check().run()
    app = click(app, "Delete saved profile")
    assert not app.exception
    assert [p.profile_id for p in service.list_profiles()] == [kept.profile_id]
    assert app.selectbox(key="saved_profile_selection").value is None
    assert app.multiselect(key="edit_skills").value == ["Python"]
    assert any("Deleted Old profile" in s.value for s in app.success)


def test_app_deleting_the_open_profile_clears_the_editor(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save profile")
    saved = service.list_profiles()[0]
    app.run()
    app.checkbox(key=f"confirm_delete_{saved.profile_id}").check().run()
    app = click(app, "Delete saved profile")
    assert not app.exception
    assert service.list_profiles() == []
    assert app.multiselect(key="edit_skills").value == []
    assert "Delete a profile" not in [e.label for e in app.sidebar.expander]


def test_app_runs_actual_agents_renders_all_sections_and_saves_feedback(service):
    app = fill_profile(AppTest.from_file(str(APP), default_timeout=15).run())
    app = click(app, "Save and recommend")
    assert not app.exception
    assert result_tabs(app) == RESULT_TABS
    result = app.session_state["dashboard_result"]
    assert result.jobs and result.gaps and result.courses and result.roadmap and result.explanations
    assert any("Ranking score:" in text.value for text in app.text)
    assert any("Evidence:" in text.value for text in app.text)
    assert len(app.get("plotly_chart")) == 1
    first_job = result.jobs[0]["job_id"]
    app = click(app, "Thumbs down")
    assert not app.exception
    assert app.session_state["dashboard_result"] is None
    assert MemoryStore(service.db_path).get_job_feedback(result.profile.profile_id) == {first_job: -1}
    app = click(app, "Save and recommend")
    assert first_job not in [j["job_id"] for j in app.session_state["dashboard_result"].jobs]


def test_settings_change_hides_stale_results(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save and recommend")
    assert result_tabs(app) == RESULT_TABS
    app.slider(key="top_k").set_value(5).run()
    assert result_tabs(app) == []
    assert any("settings changed" in message.value for message in app.info)


def test_feedback_write_failure_preserves_results_and_displays_error(service, monkeypatch):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save and recommend")
    monkeypatch.setattr(service, "set_feedback", Mock(side_effect=DashboardError("Feedback could not be saved.")))
    app = click(app, "Thumbs down")
    assert not app.exception and app.session_state["dashboard_result"] is not None
    assert any("Feedback could not be saved" in error.value for error in app.error)


def test_invalid_profile_and_unexpected_runner_failure_show_safe_errors(service):
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app = click(app, "Save and recommend")
    assert not app.exception and any("Select a target role" in message.value for message in app.error)
    service._runner_factory = Mock(side_effect=RuntimeError("private credential"))
    app = click(fill_profile(app), "Save and recommend")
    assert not app.exception and app.session_state["dashboard_result"] is None
    assert any("could not be generated" in message.value for message in app.error)
    assert all("private credential" not in message.value for message in app.error)


def test_sample_profile_prefills_the_form_without_saving(service):
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.pills(key="sample_profile").set_value("Junior data engineer").run()
    assert not app.exception
    sample = dashboard.SAMPLE_PROFILES["Junior data engineer"]
    assert app.multiselect(key="edit_skills").value == sample["skills"]
    assert app.selectbox(key="edit_role").value == "Data Engineer"
    assert service.list_profiles() == []                       # prefill only; nothing saved
    assert "sample_profile" not in [p.key for p in app.pills]  # quick start hides once skills exist


def test_suggested_question_chip_sends_the_question(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save profile")
    app.pills(key="chat_suggestion").set_value("Explain jobs").run()
    assert not app.exception
    assert len(app.chat_message) == 2                          # the question and its reply
    assert any(text.value == "Explain jobs" for text in app.text)
    assert app.pills(key="chat_suggestion").value is None      # chip resets so it can be reused


def test_recommendation_status_reports_completion(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save and recommend")
    assert not app.exception
    assert any(status.label.startswith("Recommendations ready in") for status in app.status)


def test_job_cards_link_to_the_original_posting_only_when_safe():
    jobs = [{"job_id": "j1", "title": "Data Engineer", "score": 2.0, "url": "https://www.linkedin.com/jobs/view/1"},
            {"job_id": "j2", "title": "Analyst", "score": 1.0, "url": "javascript:alert(1)"},
            {"job_id": "j3", "title": "No link", "score": 0.5}]
    ui = MagicMock()
    ui.columns.return_value = [MagicMock() for _ in range(4)]
    ui.tabs.return_value = [MagicMock() for _ in range(4)]
    render_results(replace(empty_result(), jobs=jobs), ui=ui)
    posting_links = [c for c in ui.link_button.call_args_list if c.args[0] == "View original posting"]
    assert [c.args[1] for c in posting_links] == ["https://www.linkedin.com/jobs/view/1"]


def test_matches_and_assistant_are_separate_tabs_and_profile_collapses_after_results(service):
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    top = [tab for tab in app.tabs if tab.label.endswith(("Matches", "Career assistant"))]
    assert [tab.label.split()[-1] for tab in top] == ["Matches", "assistant"]
    assert top[1].chat_input and not top[0].chat_input            # chat lives only in the assistant tab
    # Before results the profile is a plain card: its form and Save buttons can't be collapsed away
    assert "Your career profile" in [s.value for s in app.subheader]
    assert all("Save and recommend" not in [b.label for b in e.button] for e in app.expander)
    app = click(fill_profile(app), "Save and recommend")
    assert not app.exception
    assert "Edit your career profile" in [e.label for e in app.expander]   # collapsed so matches lead
    matches = next(tab for tab in app.tabs if tab.label.endswith("Matches"))
    assert [tab.label for tab in matches.tabs] == RESULT_TABS              # results render inside Matches
