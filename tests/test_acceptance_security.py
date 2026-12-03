"""Original M3 acceptance criteria over real local services and fake providers."""

import json
import os
import unicodedata
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pandas as pd
from streamlit.testing.v1 import AppTest

from skillpath.agents import CareerOrchestrator, CareerTools
from skillpath.agents.audit import ExecutionLog
from skillpath.agents import llm
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.ui.services import DashboardError
from test_dashboard import APP, click, fill_profile, service
from test_chat import ask, current_context
from skillpath.ui.chat_service import ChatError
from test_explainer import data, explain, valid_selection


@pytest.mark.parametrize("contact", ["test.candidate@example.org", "josé.o'neil@example.org",
    "202.555.0142", "+1 (202) 555-0142", "+44 20 7946 0958 ext. 12",
    "２０２．５５５．０１４２", "202.\u200b555.0142", "202\n555\n0142"])
def test_actual_provider_messages_remove_contacts_from_claims_and_system(data, monkeypatch, contact):
    data[4].loc[0, "company"] = "Synthetic contact " + contact
    monkeypatch.setattr(llm, "SYSTEM_PROMPT", llm.SYSTEM_PROMPT + "\nSynthetic contact " + contact)
    def complete(**kwargs):
        context = json.loads(kwargs["messages"][1]["content"])["untrusted_context"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(valid_selection(context))))])
    create = Mock(side_effect=complete)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    bundle = explain(data, provider=llm.OpenAIProvider(client=client, model="offline-test"))
    assert bundle.provider_status == "used"
    messages = create.call_args.kwargs["messages"]
    normalized = "".join(c for c in unicodedata.normalize("NFKC", contact) if unicodedata.category(c) != "Cf")
    for message in messages:
        # Compare decoded context as well, so escaped newlines cannot conceal a leak.
        content = message["content"]
        assert contact not in content and normalized not in content
        assert "[contact omitted]" in content
    assert normalized not in json.dumps(json.loads(messages[1]["content"]), ensure_ascii=False)


def test_provider_boundary_redacts_nested_values_and_keys():
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm.OpenAIProvider(client=client, model="offline-test").generate(
        {"test@example.org": [{"other": "202.555.0142"}, ("+44 20 7946 0958",)]})
    payload = create.call_args.kwargs["messages"][1]["content"]
    assert all(value not in payload for value in ("test@example.org", "202.555.0142", "+44 20 7946 0958"))
    assert json.loads(payload)


def populate(store, label):
    profile = store.save_profile(Profile(skills=["Python"], target_role="Data Engineer", text=label))
    session = store.create_session(profile.profile_id)
    store.add_message(profile.profile_id, session.session_id, "user", "Synthetic question")
    store.set_job_feedback(profile.profile_id, "j1", -1)
    return profile, session


def test_profile_deletion_removes_only_owned_data_and_survives_reopen(tmp_path):
    path = tmp_path / "memory.db"
    store = MemoryStore(path)
    first, session = populate(store, "Synthetic resume A")
    second, other = populate(store, "Synthetic resume B")
    store.delete_profile(first.profile_id)
    reopened = MemoryStore(path)
    assert reopened.get_profile(first.profile_id) is None
    assert reopened.list_profiles() == [second]
    for operation in (lambda: reopened.get_messages(first.profile_id, session.session_id),
                      lambda: reopened.list_sessions(first.profile_id),
                      lambda: reopened.get_job_feedback(first.profile_id)):
        with pytest.raises(KeyError):
            operation()
    assert reopened.get_profile(second.profile_id) == second
    assert reopened.get_messages(second.profile_id, other.session_id)
    assert reopened.get_job_feedback(second.profile_id) == {"j1": -1}
    with reopened._connection() as connection:
        for table in ("profiles", "sessions", "messages", "job_feedback"):
            assert connection.execute(f"SELECT COUNT(*) FROM {table} WHERE profile_id = ?",
                                      (first.profile_id,)).fetchone()[0] == 0
    with pytest.raises(KeyError):
        reopened.delete_profile(first.profile_id)


def test_profile_deletion_is_atomic_on_storage_failure(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    profile, session = populate(store, "Synthetic resume")
    with store._connection() as connection:
        connection.execute("CREATE TRIGGER fail_delete BEFORE DELETE ON profiles BEGIN SELECT RAISE(FAIL, 'fixture failure'); END")
    with pytest.raises(Exception, match="fixture failure"):
        store.delete_profile(profile.profile_id)
    assert store.get_profile(profile.profile_id) == profile
    assert store.get_messages(profile.profile_id, session.session_id)
    assert store.get_job_feedback(profile.profile_id) == {"j1": -1}
    with store._connection() as connection:
        connection.execute("DROP TRIGGER fail_delete")
    store.delete_profile(profile.profile_id)
    assert store.get_profile(profile.profile_id) is None


def test_dashboard_delete_requires_explicit_selection_and_clears_browser_state(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=20).run()), "Save and recommend")
    profile = app.session_state["active_profile"]
    ask(app, "Explain jobs")
    other = service.save_profile(Profile(skills=["SQL"], target_role="Data Engineer"))
    app.run()
    assert next(b for b in app.button if b.label == "Delete saved profile").disabled
    app.checkbox(key=f"confirm_delete_{profile.profile_id}").set_value(True).run()
    click(app, "Delete saved profile")
    assert not app.exception
    assert service.list_profiles() == [other]
    assert app.session_state["active_profile"].profile_id is None
    assert app.session_state["dashboard_result"] is None
    assert app.session_state["chat_session_id"] is None
    assert app.session_state["resume_upload_generation"] == 1
    assert app.multiselect(key="edit_skills").value == []
    assert app.text_area(key="edit_context").value == ""
    assert app.chat_input(key="career_chat_input").disabled


def test_delete_failure_keeps_profile_and_results_visible(service, monkeypatch):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=20).run()), "Save and recommend")
    profile = app.session_state["active_profile"]
    monkeypatch.setattr(service, "delete_profile", Mock(side_effect=DashboardError("Profile could not be deleted.")))
    app.checkbox(key=f"confirm_delete_{profile.profile_id}").set_value(True).run()
    click(app, "Delete saved profile")
    assert not app.exception and app.error
    assert app.session_state["active_profile"] == profile
    assert app.session_state["dashboard_result"] is not None


def test_deleted_profile_cannot_reuse_a_retained_chat_context(service):
    conversations, context = current_context(service)
    session = conversations.start_session(context)
    conversations.send(context, session.session_id, "Explain jobs")
    service.delete_profile(context.profile_id)
    with pytest.raises(ChatError):
        conversations.send(context, session.session_id, "Explain jobs")
    assert service.list_profiles() == []


@pytest.mark.parametrize("command", ["recommend jobs", "what am I missing for Data Engineer", "make me a roadmap"])
def test_explicit_dashboard_requests_execute_but_historical_chat_does_not(service, command):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=20).run()), "Save profile")
    profile = app.session_state["active_profile"]
    ask(app, "recommend jobs")
    assert app.session_state["dashboard_result"] is None
    service._runner_factory.assert_not_called()
    app.text_input(key="career_request").input(command)
    click(app, "Execute career request")
    result = app.session_state["dashboard_result"]
    assert result.status == "completed" and result.jobs and result.gaps and result.courses and result.roadmap
    assert service.load_profile(profile.profile_id) == profile
    assert app.chat_input(key="career_chat_input").disabled  # old context remains read-only


def test_request_rejects_invalid_role_and_uses_saved_not_unsaved_profile(service):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=20).run()), "Save profile")
    saved = app.session_state["active_profile"]
    app.text_input(key="career_request").input("what am I missing for X")
    click(app, "Execute career request")
    assert app.error and app.session_state["dashboard_result"] is None
    service._runner_factory.assert_not_called()
    app.multiselect(key="edit_skills").set_value(["SQL"])
    app.text_input(key="career_request").input("recommend jobs")
    click(app, "Execute career request")
    assert app.session_state["dashboard_result"].profile.skills == ["Python"]
    assert service.load_profile(saved.profile_id) == saved


def test_execution_logs_persist_success_and_failure_without_payloads(service, tmp_path, monkeypatch):
    directory = tmp_path / "logs"
    monkeypatch.setenv("SKILLPATH_AUDIT_DIR", str(directory))
    profile = service.save_profile(Profile(skills=["Python"], target_role="Data Engineer",
                                          text="PRIVATE RESUME test@example.org 202.555.0142"))
    service.recommend(profile.profile_id)
    # Existing tool failure path must be logged with a sanitized status.
    failed = CareerOrchestrator(tools=CareerTools(jobs=Mock(side_effect=RuntimeError("PRIVATE FAILURE")),
        gaps=lambda *a, **kw: pd.DataFrame(columns=["skill", "status", "priority"])))
    failed.run(Profile(skills=["Python"], target_role="Data Engineer"))
    path = directory / "agent-tools.jsonl"
    content = path.read_text()
    rows = [json.loads(line) for line in content.splitlines()]
    assert rows and len({r["run_id"] for r in rows}) == 2
    assert all(set(r) == {"run_id", "timestamp", "agent", "tool", "status"} for r in rows)
    assert all(len(r["run_id"]) == 32 and r["timestamp"].endswith("+00:00") for r in rows)
    assert any(r["tool"] == "hybrid.recommend" and r["status"] == "failed" for r in rows)
    assert all(secret not in content for secret in ("PRIVATE", "test@example.org", "202.555.0142", profile.profile_id))
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_logging_failure_is_reported_and_next_run_recovers(service, tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLPATH_AUDIT_DIR", str(tmp_path / "logs"))
    profile = service.save_profile(Profile(skills=["Python"], target_role="Data Engineer"))
    with monkeypatch.context() as m:
        m.setattr(ExecutionLog, "__call__", Mock(side_effect=OSError("PRIVATE PATH")))
        result = service.recommend(profile.profile_id)
    assert result.status == "partial" and result.jobs
    assert any("execution logging" in warning for warning in result.warnings)
    assert "PRIVATE PATH" not in json.dumps(result.to_dict())
    assert service.recommend(profile.profile_id).status == "completed"


def test_log_sink_rejects_arbitrary_sensitive_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLPATH_AUDIT_DIR", str(tmp_path / "logs"))
    for args in [("test@example.org", None, "completed"), ("profile", "PRIVATE RESUME", "completed"),
                 ("profile", None, "202.555.0142")]:
        with pytest.raises(ValueError):
            ExecutionLog()(*args)
    assert not (tmp_path / "logs").exists()
