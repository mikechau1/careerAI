"""Regressions for observed M3 trust-boundary and interrupted-write risks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
import os
import sqlite3
from unittest.mock import Mock

import pandas as pd
from pypdf import PdfWriter
import pytest

from skillpath.agents import CareerOrchestrator, CareerTools
from skillpath.agents.evidence import EvidenceRetriever
from skillpath.agents.explanation_models import Evidence, GroundedClaim
from skillpath.agents.guardrails import claim_sources, safe_url, unsafe_payload
from skillpath.agents.tools import frame_result
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.ui.chat_service import ChatError
from skillpath.ui.services import DashboardError, DashboardService, profile_from_form
from skillpath.validation import MAX_MESSAGE, validate_profile
from test_explainer import data, explain, valid_selection
from test_dashboard import APP, click, fill_profile, service
from test_chat import ask, current_context
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("field,value", [("text", "x" * 20001), ("skills", ["SQL"] * 401),
    ("skills", ["x" * 151]), ("title", []), ("title", "x" * 151), ("profile_id", 1),
    ("profile_id", "x" * 257), ("highest_degree", {}), ("years_experience", float("inf")),
    ("years_experience", 10 ** 1000), ("skill_levels", {"SQL": "expert"})])
def test_profile_bounds_apply_before_storage_or_expensive_tools(tmp_path, field, value):
    profile = replace(Profile(skills=["Python"], target_role="Data Engineer"), **{field: value})
    with pytest.raises(ValueError):
        validate_profile(profile)
    store = MemoryStore(tmp_path / "memory.db")
    with pytest.raises(ValueError):
        store.save_profile(profile)
    assert store.list_profiles() == []
    jobs = Mock(side_effect=AssertionError("must not reach recommendations"))
    result = CareerOrchestrator(tools=CareerTools(jobs=jobs)).run(profile)
    assert result.status == "clarification_required"
    jobs.assert_not_called()


@pytest.mark.parametrize("options", [{"k": 51}, {"n_gaps": 21}, {"per_skill": 6}, {"k": 10 ** 1000}])
def test_workflow_operation_bounds_fail_before_tools(options):
    jobs = Mock()
    with pytest.raises(ValueError):
        CareerOrchestrator(tools=CareerTools(jobs=jobs)).run(Profile(), **options)
    jobs.assert_not_called()


@pytest.mark.parametrize("url", ["https://example.org\x00/path", "https://example.org:99999/x", "https://example.org:bad/x",
    "https://example.org/%0aHeader", "https://example.org/%2500", "https://example.org\\@evil.org/x",
    "https://example.org/\u200bhidden", "https://example.org/" + "a" * 2048,
    "https://example.org%40evil.org/path", "https://example.org:/path"])
def test_control_obfuscated_and_malformed_urls_are_rejected(url):
    assert safe_url(url) is None
    assert safe_url("https://example.org/a%20real%20course?q=sql") is not None


def test_cyclic_deep_and_wide_payloads_are_bounded():
    cyclic = []
    cyclic.append(cyclic)
    assert unsafe_payload(cyclic)
    deep = "normal"
    for _ in range(12):
        deep = [deep]
    assert unsafe_payload(deep)
    assert unsafe_payload(["SQL"] * 401)
    assert not unsafe_payload({"skills": ["SQL", "Python"], "description": "Normal career data"})


@pytest.mark.parametrize("title", ["Python Developer: Data Platforms", "Developer: Data Platforms",
    "System: Infrastructure Operations", "Assistant: Career Services", "User: Experience Research"])
def test_legitimate_titles_survive_result_evidence_and_orchestrator_paths(service, toy_jobs, title):
    toy_jobs["title"] = title
    profile = service.save_profile(Profile(skills=["Python"], target_role="Data Engineer"))
    result = service.recommend(profile.profile_id, k=4, weeks=4)
    assert result.status == "completed" and len(result.jobs) == 4
    assert all(job["title"] == title for job in result.jobs)
    assert len(frame_result(pd.DataFrame(result.jobs), {"job_id", "title", "score"})) == 4
    postings = [e for e in result.explanations.evidence if e.kind == "job_posting"]
    assert len(postings) == 4 and all(e.fields["title"] == title for e in postings)
    assert all(claim_sources(claim, item.kind, item.item_id, result.explanations.evidence)
               for item in result.explanations.items for claim in item.claims)


def test_result_records_can_share_acyclic_metadata():
    shared = {"skills": ["SQL"]}
    frame = pd.DataFrame([{"job_id": "a", "metadata": shared}, {"job_id": "b", "metadata": shared}])
    assert len(frame_result(frame, {"job_id"})) == 2
    shared["self"] = shared
    with pytest.raises(ValueError, match="unsafe"):
        frame_result(frame, {"job_id"})


def test_oversized_result_frames_and_skill_collections_do_not_reach_generation(data):
    with pytest.raises(ValueError):
        frame_result(pd.DataFrame({"x": [1] * 201}), {"x"})
    profile, jobs, gaps, courses, postings, catalog = data
    catalog.loc[0, "skills"] = ["SQL"] * 401
    result = explain(data)
    assert any("excluded" in warning for warning in result.warnings)
    assert not any(e.kind == "course_catalog" for e in result.evidence)
    with pytest.raises(ValueError):
        EvidenceRetriever().retrieve(jobs=pd.concat([jobs] * 201, ignore_index=True))


def test_cross_item_and_duplicate_citations_are_not_resolved():
    first = Evidence("job_posting:j1", "job_posting", "j1", "source", {})
    second = Evidence("job_posting:j2", "job_posting", "j2", "source", {})
    assert claim_sources(GroundedClaim("job:j1:fit", "Fit", (first.evidence_id,)), "job", "j1", (first,))
    assert not claim_sources(GroundedClaim("job:j1:fit", "Fit", (second.evidence_id,)), "job", "j1", (second,))
    assert not claim_sources(GroundedClaim("job:j1:fit", "Fit", (first.evidence_id,)), "job", "j1", (first, first))


def test_provider_never_receives_raw_question_resume_contacts_descriptions_or_urls(data):
    data[0].text = "PRIVATE RESUME with address and phone"
    data[4].loc[0, "description"] = "PRIVATE DOCUMENT recruiter@example.org +1 (415) 555-9876"
    data[4].loc[0, "company"] = "Contact recruiter@example.org +1 (415) 555-9876"
    provider = Mock(generate=Mock(side_effect=valid_selection))
    result = explain(data, provider=provider, request="Explain jobs. My private note is user@example.org")
    assert result.provider_status == "used"
    context = json.dumps(provider.generate.call_args.args[0])
    for secret in ("PRIVATE RESUME", "PRIVATE DOCUMENT", "recruiter@example.org", "user@example.org", "555-9876", "https://example.org/sql"):
        assert secret not in context
    assert context.find("approved_items") >= 0


def test_provider_identifiers_cannot_leak_url_or_contact_shaped_source_ids(data):
    source_id = "https://example.org/private/contact@example.org"
    data[1].loc[:, "job_id"] = source_id
    data[4].loc[0, "job_id"] = source_id
    provider = Mock(generate=Mock(side_effect=valid_selection))
    result = explain(data, provider=provider)
    assert result.provider_status == "used"
    payload = json.dumps(provider.generate.call_args.args[0])
    assert "contact@example.org" not in payload and source_id not in payload
    assert result.items[0].item_id == source_id


def test_external_tracing_is_disabled_even_when_environment_enables_it(monkeypatch, toy_jobs, request):
    from langsmith import utils
    import langsmith
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    # StructuredTool can cache SDK environment lookups before this test changes them.
    utils.get_env_var.cache_clear()
    request.addfinalizer(utils.get_env_var.cache_clear)
    monkeypatch.setattr(langsmith.Client, "create_run", Mock(side_effect=AssertionError("external trace")))
    observed = []
    def jobs(profile, **kwargs):
        observed.append(utils.tracing_is_enabled())
        return toy_jobs.assign(score=0.5)[["job_id", "title", "role_family", "company", "location", "score"]]
    tools = CareerTools(jobs=jobs, gaps=lambda *a, **kw: pd.DataFrame(columns=["skill", "status", "priority"]))
    result = CareerOrchestrator(tools=tools).run(Profile(text="PRIVATE RESUME", skills=["Python"], target_role="Data Engineer"))
    assert result.status == "completed" and observed == [False]
    assert "PRIVATE RESUME" not in json.dumps([e.__dict__ for e in result.trace])
    assert utils.tracing_is_enabled() is True  # no global environment/context mutation


@pytest.mark.parametrize("data,filename", [(b"%PDF-fake", "resume.txt"), (b"bad", "resume.pdf"),
    (b"abc\x00binary", "resume.txt"), (b"\xff\xfe", "resume.md"), (b"normal", "bad\x00.txt")])
def test_upload_type_signature_and_encoding_must_agree(tmp_path, data, filename):
    service = DashboardService(db_path=tmp_path / "memory.db")
    with pytest.raises(DashboardError):
        service.import_resume(data, filename)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("encrypted", [False, True])
def test_encrypted_and_excessive_page_pdfs_are_rejected_before_extraction(tmp_path, encrypted):
    writer = PdfWriter()
    for _ in range(1 if encrypted else 21):
        writer.add_blank_page(width=100, height=100)
    if encrypted:
        writer.encrypt("test-password")
    output = io.BytesIO()
    writer.write(output)
    with pytest.raises(DashboardError):
        DashboardService(db_path=tmp_path / "memory.db").import_resume(output.getvalue(), "resume.pdf")
    assert list(tmp_path.iterdir()) == []


def test_bad_form_title_produces_safe_dashboard_error():
    with pytest.raises(DashboardError):
        profile_from_form(skills=["SQL"], context="", target_role="Data Engineer", title={"private": "value"})


def test_streamlit_upload_and_browser_exception_configuration_is_active():
    from streamlit import config
    assert config.get_option("server.maxUploadSize") == 5
    assert config.get_option("client.showErrorDetails") in (False, "none")


def test_new_database_permissions_and_message_identifier_bounds(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    if os.name == "posix":
        assert store.db_path.stat().st_mode & 0o777 == 0o600
    profile = store.save_profile(Profile(profile_id="1"))
    session = store.create_session(profile.profile_id)
    with pytest.raises(ValueError):
        store.get_profile(1)  # SQLite must not coerce a numeric owner to the string owner
    with pytest.raises(ValueError):
        store.add_message(profile.profile_id, session.session_id, "user", "x" * (MAX_MESSAGE + 1))
    with pytest.raises(ValueError):
        store.set_job_feedback(profile.profile_id, "j" * 257, 1)


def test_atomic_turn_failure_rolls_back_both_messages(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    profile = store.save_profile(Profile())
    session = store.create_session(profile.profile_id)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute("""CREATE TRIGGER reject_assistant AFTER INSERT ON messages WHEN NEW.role = 'assistant'
                              BEGIN SELECT RAISE(FAIL, 'simulated private error'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        store.append_chat_turn(profile.profile_id, session.session_id, "Question", "Answer", expected_last_message_id=None)
    assert store.get_messages(profile.profile_id, session.session_id) == []
    with sqlite3.connect(store.db_path) as connection:
        connection.execute("DROP TRIGGER reject_assistant")
    store.append_chat_turn(profile.profile_id, session.session_id, "Question", "Answer", expected_last_message_id=None)
    assert [m.role for m in store.get_messages(profile.profile_id, session.session_id)] == ["user", "assistant"]


def test_concurrent_turns_accept_only_one_matching_tail_and_preserve_profile_isolation(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    profile = store.save_profile(Profile())
    other = store.save_profile(Profile())
    session = store.create_session(profile.profile_id)
    def append(index):
        local = MemoryStore(store.db_path)
        try:
            local.append_chat_turn(profile.profile_id, session.session_id, f"Question {index}", "Answer", expected_last_message_id=None)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(append, range(2))) == [False, True]
    assert len(store.get_messages(profile.profile_id, session.session_id)) == 2
    with pytest.raises(KeyError):
        store.append_chat_turn(other.profile_id, session.session_id, "bad", "bad", expected_last_message_id=None)
    assert store.list_sessions(other.profile_id) == []


def test_chat_history_bounds_preserve_data_and_refuse_new_turns(service):
    chats, context = current_context(service)
    session = chats.start_session(context)
    for index in range(200):
        chats.store.add_message(context.profile_id, session.session_id, "assistant", f"Legacy message {index}")
    with pytest.raises(ChatError):
        chats.send(context, session.session_id, "Explain jobs")
    assert len(chats.store.get_messages(context.profile_id, session.session_id)) == 201


def test_feedback_bound_allows_updates_clear_and_recovery_without_affecting_other_profiles(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    profile = store.save_profile(Profile())
    other = store.save_profile(Profile())
    for index in range(200):
        store.set_job_feedback(profile.profile_id, f"j{index}", 1)
    with pytest.raises(ValueError):
        store.set_job_feedback(profile.profile_id, "overflow", 1)
    store.set_job_feedback(profile.profile_id, "j0", -1)
    store.clear_job_feedback(profile.profile_id, "j1")
    store.set_job_feedback(profile.profile_id, "replacement", 1)
    assert len(store.get_job_feedback(profile.profile_id)) == 200
    assert store.get_job_feedback(profile.profile_id)["j0"] == -1
    assert store.get_job_feedback(other.profile_id) == {}


def test_legacy_excess_feedback_is_not_passed_to_expensive_hybrid_inference(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    profile = store.save_profile(Profile(skills=["Python"], target_role="Data Engineer"))
    with sqlite3.connect(store.db_path) as connection:
        connection.executemany("INSERT INTO job_feedback(profile_id, job_id, value) VALUES (?, ?, ?)",
                               [(profile.profile_id, f"j{i}", 1) for i in range(201)])
    jobs = Mock(side_effect=AssertionError("oversized feedback must not reach hybrid"))
    tools = CareerTools(jobs=jobs, gaps=lambda *a, **kw: pd.DataFrame(columns=["skill", "status", "priority"]))
    result = CareerOrchestrator(tools=tools, memory=store).run(profile_id=profile.profile_id)
    assert result.status == "partial"
    jobs.assert_not_called()


def test_duplicate_or_malformed_tool_ids_cannot_create_duplicate_ui_controls():
    for frame in (pd.DataFrame({"job_id": ["j1", "j1"]}), pd.DataFrame({"job_id": [1]})):
        with pytest.raises(ValueError):
            frame_result(frame, {"job_id"})


def test_ambiguous_source_rows_are_discarded_before_record_materialization(data, monkeypatch):
    corpus = pd.concat([data[4].iloc[[0]]] * 1000, ignore_index=True)
    original = pd.DataFrame.to_dict
    def bounded(frame, *args, **kwargs):
        assert len(frame) <= 200, "ambiguous bulk source rows must not be materialized"
        return original(frame, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "to_dict", bounded)
    result = explain(data, job_loader=lambda: corpus)
    assert not any(e.kind == "job_posting" for e in result.evidence)
    assert any("Ambiguous job source IDs" in warning for warning in result.warnings)


def test_profile_feedback_race_is_rechecked_inside_atomic_turn(service, monkeypatch):
    chats, context = current_context(service)
    session = chats.start_session(context)
    original = chats.store.append_chat_turn
    def raced(*args, **kwargs):
        chats.store.set_job_feedback(context.profile_id, "j1", -1)
        return original(*args, **kwargs)
    monkeypatch.setattr(chats.store, "append_chat_turn", raced)
    with pytest.raises(ChatError):
        chats.send(context, session.session_id, "Explain jobs")
    assert chats.history(context.profile_id, session.session_id) == []


def test_ui_preserves_unsaved_draft_after_atomic_failure_and_can_retry(service, monkeypatch):
    app = click(fill_profile(AppTest.from_file(str(APP), default_timeout=15).run()), "Save and recommend")
    chats = service.conversations()
    original = chats.store.append_chat_turn
    monkeypatch.setattr(chats.store, "append_chat_turn", Mock(side_effect=OSError("private storage details")))
    app = ask(app, "Explain jobs")
    assert not app.chat_message
    assert app.session_state["chat_unsent"]["question"] == "Explain jobs"
    assert all("private storage" not in error.value for error in app.error)
    monkeypatch.setattr(chats.store, "append_chat_turn", original)
    app = click(app, "Retry unsaved message")
    assert not app.exception and len(app.chat_message) == 2
