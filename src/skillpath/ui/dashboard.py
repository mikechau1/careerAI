"""Streamlit dashboard; all ranking and explanation work stays in existing agents."""

import time

import streamlit as st

from skillpath.data.roles import ROLE_FAMILIES
from skillpath.profile import Profile
from skillpath.skills.taxonomy import load_taxonomy
from skillpath.ui.presentation import markdown_text, render_results
from skillpath.ui.services import DashboardError, DashboardService, artifact_status, profile_from_form, profile_signature
from skillpath.ui.chat import render_chat
from skillpath.agents.requests import parse_request
from skillpath.ui.theme import brand, empty_state, eyebrow, steps


PIPELINE_STEPS = "Profile agent → Job market agent → Learning agent → Explainer agent"

# One-click starting points for first-time users and demos. They only prefill the form;
# nothing is saved until the user chooses Save. Skill names are canonical taxonomy names.
SAMPLE_PROFILES = {
    "Junior data engineer": dict(
        title="Junior data engineer", target_role="Data Engineer",
        skills=["Python", "SQL", "ETL", "Apache Airflow", "Git", "Docker"],
        text="One year building SQL reports and small Python ETL jobs. Want to move into cloud data pipelines."),
    "ML engineer": dict(
        title="Machine learning engineer (new grad)", target_role="AI/ML Engineer",
        skills=["Python", "Machine Learning", "PyTorch", "scikit-learn", "SQL", "Docker"],
        text="M.S. coursework in deep learning and recommender systems; built a RAG chatbot. Looking for ML engineering roles."),
    "Frontend developer": dict(
        title="Frontend developer", target_role="Software Engineer",
        skills=["JavaScript", "TypeScript", "React", "HTML", "CSS", "Git"],
        text="Two years building React web apps. Interested in full-stack work and better testing practices."),
}


def create_service():
    return DashboardService()


def toast(message: str, icon=":material/check_circle:"):
    """Brief, auto-dismissing confirmation for a successful action (shown on the next render)."""
    st.session_state.setdefault("pending_toasts", []).append((message, icon))


def _flush_toasts():
    for message, icon in st.session_state.pop("pending_toasts", []):
        st.toast(markdown_text(message), icon=icon)


def _apply_sample():
    name = st.session_state.get("sample_profile")
    if name in SAMPLE_PROFILES:
        _set_editor(Profile(**SAMPLE_PROFILES[name]))
        toast(f"Loaded the {name} sample. Review it, then choose Save and recommend.", ":material/person:")
    st.session_state["sample_profile"] = None


def _set_editor(profile: Profile):
    st.session_state["active_profile"] = profile
    values = {"edit_skills": list(profile.skills), "edit_context": profile.text,
              "edit_role": profile.target_role, "edit_title": profile.title or "",
              "edit_years": profile.years_experience, "edit_degree": profile.highest_degree}
    st.session_state.update(values)
    st.session_state["dashboard_result"] = None
    st.session_state["result_signature"] = None


def render_dashboard():
    if "dashboard_service" not in st.session_state:
        st.session_state["dashboard_service"] = create_service()
    service = st.session_state["dashboard_service"]
    deleted_id = st.session_state.pop("profile_deleted", None)
    if deleted_id:
        # Clear the dropdown before it is drawn: its options no longer include the deleted profile.
        st.session_state["saved_profile_selection"] = None
    active_profile = st.session_state.get("active_profile")
    if deleted_id and active_profile is not None and active_profile.profile_id == deleted_id:
        _set_editor(Profile())
        st.session_state["chat_profile_id"] = None
        st.session_state["chat_session_id"] = None
        st.session_state["chat_conversation_selection"] = None
        st.session_state.pop("chat_unsent", None)
        st.session_state.pop("last_run", None)
        st.session_state.pop("feedback_pending_refresh", None)
        st.session_state["resume_upload_generation"] = st.session_state.get("resume_upload_generation", 0) + 1
    if "active_profile" not in st.session_state:
        _set_editor(Profile())
    eyebrow("Agentic career recommender")
    st.title("SkillPath AI")
    st.caption("Career recommendations, skill gaps, and a practical learning path. No paid API key required.")
    # The step cards double as a progress tracker. Drawn now from the state at the start of the run
    # (so they stay visible during a long pipeline run), then refreshed at the end of the run to
    # reflect saves and results produced further down this script.
    if "dashboard_notice" in st.session_state:
        st.success(markdown_text(st.session_state.pop("dashboard_notice")))
    steps_slot = st.empty()
    early_stage = 2 if st.session_state.get("dashboard_result") is not None else (
        1 if st.session_state["active_profile"].profile_id else 0)
    with steps_slot.container():
        steps(early_stage, key_suffix="-early")
    _flush_toasts()

    readiness = artifact_status()
    ready = all(row["Present"] for row in readiness)
    with st.expander("Data readiness" if not ready else "Data readiness: all artifacts present", expanded=not ready):
        st.dataframe(readiness, hide_index=True)
        st.caption("These are file-presence checks. Job ranking also needs compatible indexes and the local embedding model.")
        if not ready:
            st.info("Some real-data artifacts are missing. Profile editing and saving still work; recommendations may be partial or unavailable.")
        st.text("Prepare annotated jobs/courses and M2 model artifacts using the repository README and data/README.md.")

    with st.sidebar:
        brand()
        # Drawn now so it stays visible during a long pipeline run, then redrawn at the end of the
        # run so it reflects saves made further down this script.
        summary_slot = st.empty()
        with summary_slot.container():
            _render_profile_summary(st.session_state["active_profile"], key="card-active-profile-early")
        st.subheader("Local profiles")
        st.caption("Saved profiles on this computer are not login accounts.")
        try:
            profiles = service.list_profiles()
        except DashboardError as error:
            profiles = []
            st.error(markdown_text(str(error)))
        by_id = {p.profile_id: p for p in profiles}
        selected = st.selectbox("Saved profile", [None, *by_id], key="saved_profile_selection",
                                format_func=lambda key: "Select a profile" if key is None else
                                f"{by_id[key].title or by_id[key].target_role or 'Profile'} ({key[:8]})")
        if st.button("Load profile", key="load_profile", disabled=selected is None,
                     icon=":material/folder_open:", width="stretch"):
            try:
                _set_editor(service.load_profile(selected))
                st.toast("Profile loaded", icon=":material/folder_open:")
            except DashboardError as error:
                st.error(markdown_text(str(error)))
        if st.button("New profile", key="new_profile", icon=":material/add:", width="stretch"):
            _set_editor(Profile())
        _render_delete_profile(service, by_id, selected)
        st.divider()
        st.subheader("Recommendation settings")
        k = st.slider("Number of jobs", 1, 20, 10, key="top_k")
        weeks = st.slider("Roadmap weeks", 4, 8, 6, key="plan_weeks")
        use_llm = st.checkbox("Use configured LLM for explanations", value=False, key="use_llm",
                                 help="Optional. Uses existing provider configuration; falls back to evidence-based explanations on failure.")

    active = st.session_state["active_profile"]
    has_results = st.session_state.get("dashboard_result") is not None
    try:
        skill_options = sorted(set(load_taxonomy().skills) | set(st.session_state["edit_skills"]))
    except Exception:
        st.error("The skill taxonomy could not be loaded. Check the local project setup.")
        return
    roles = [None, *(name for name, _ in ROLE_FAMILIES)]
    # Existing profiles may predate today's role/degree choices. Preserve their
    # values so they can be reviewed and corrected, rather than silently dropped.
    if st.session_state["edit_role"] not in roles:
        roles.append(st.session_state["edit_role"])
    degrees = [None, "Associate", "Bachelor's", "Master's", "PhD"]
    if st.session_state["edit_degree"] not in degrees:
        degrees.append(st.session_state["edit_degree"])

    # Before there are results the profile is a plain card, so the form, resume import, and Save
    # buttons can't be collapsed out of sight. Once results exist it becomes a collapsed expander,
    # so the matches come first.
    if has_results:
        profile_box = st.expander("Edit your career profile", expanded=False)
    else:
        profile_box = st.container(border=True, key="card-profile")
    with profile_box:
        if not has_results:
            st.subheader("Your career profile", anchor=False)
        note_col, import_col = st.columns([3, 1.3], vertical_alignment="center")
        with note_col:
            if active.profile_id:
                st.caption("Editing saved profile: " + active.profile_id[:8])
            elif not st.session_state["edit_skills"]:
                # Optional quick start for an empty, unsaved profile. Never blocks manual entry.
                st.pills("New here? Start from a sample profile", list(SAMPLE_PROFILES), key="sample_profile",
                         on_change=_apply_sample, selection_mode="single")
        # A popover, because Streamlit doesn't allow an expander inside this expander.
        with import_col.popover("Import a resume", icon=":material/upload_file:", width="stretch"):
            upload = st.file_uploader("PDF, TXT, or Markdown resume", type=["pdf", "txt", "md"],
                                      key=f"resume_upload_{st.session_state.get('resume_upload_generation', 0)}")
            st.caption("Uploaded files stay in memory. Saving a profile stores its entered/extracted text in local SQLite.")
            if st.button("Extract profile from resume", key="extract_resume", disabled=upload is None):
                try:
                    parsed = service.import_resume(upload.getvalue(), upload.name, previous=st.session_state["active_profile"])
                    _set_editor(parsed)
                    st.info("Review the extracted skills, experience, and target role before saving.")
                except DashboardError as error:
                    st.error(markdown_text(str(error)))
        with st.form("career_profile", border=False):
            title_col, role_col = st.columns(2)
            title_col.text_input("Current title or profile label", key="edit_title", max_chars=150,
                                 placeholder="e.g. Junior data analyst")
            role_col.selectbox("Target role", roles, key="edit_role", format_func=lambda value: value or "Choose a target role")
            st.multiselect("Skills", skill_options, key="edit_skills", placeholder="Search 347 skills, e.g. Python, SQL, Docker")
            years_col, degree_col = st.columns(2)
            years_col.number_input("Years of experience (optional)", min_value=0.0, max_value=60.0, step=0.5,
                                   value=None, key="edit_years")
            degree_col.selectbox("Highest degree (optional)", degrees, key="edit_degree",
                                 format_func=lambda value: value or "Not specified")
            st.text_area("Experience, interests, and goals", key="edit_context", height=140, max_chars=20000,
                           placeholder="What have you worked on, and where do you want to go next?",
                           help="Describe work experience, areas you want to explore, or review extracted resume text.")
            run_col, save_col, _ = st.columns([2, 1.3, 3])
            run = run_col.form_submit_button("Save and recommend", type="primary", icon=":material/auto_awesome:",
                                             width="stretch")
            save = save_col.form_submit_button("Save profile", icon=":material/save:", width="stretch")
    if save or run:
        # Never leave an old profile/settings result visible after a submitted edit.
        st.session_state["dashboard_result"] = None
        st.session_state.pop("last_run", None)
        try:
            profile = profile_from_form(skills=st.session_state["edit_skills"], context=st.session_state["edit_context"],
                                        target_role=st.session_state["edit_role"], title=st.session_state["edit_title"],
                                        years=st.session_state["edit_years"], degree=st.session_state["edit_degree"], previous=active)
            saved = service.save_profile(profile)
            st.session_state["active_profile"] = saved
            if not run:
                st.toast("Profile saved locally", icon=":material/check_circle:")
            else:
                # The pipeline is a single call, so show which agents run and the elapsed time
                # rather than inventing per-step progress.
                with st.status("Running the recommendation pipeline...", expanded=True) as status:
                    st.caption(PIPELINE_STEPS)
                    started = time.perf_counter()
                    with st.spinner("Ranking jobs, analyzing skill gaps, and building your learning path...",
                                    show_time=True):
                        result = service.recommend(saved.profile_id, k=k, weeks=weeks, use_llm=use_llm)
                    status.update(label="Pipeline finished", state="complete", expanded=False)
                st.session_state["dashboard_result"] = result
                st.session_state["result_signature"] = profile_signature(saved, k=k, weeks=weeks, use_llm=use_llm)
                st.session_state["last_run"] = {"elapsed": time.perf_counter() - started, "status": result.status}
                toast("Profile saved. Your matches are ready in the Matches tab.", ":material/auto_awesome:")
                # Rerun once so the profile collapses and the Matches tab leads with the results.
                st.rerun()
        except DashboardError as error:
            st.error(markdown_text(str(error)))

    with st.expander("Run a career request"):
        st.caption("Explicitly runs recommendations using the saved profile and current settings. "
                   "Save profile-form edits first. A role in the command affects this run, not the saved profile. "
                   "Historical chat only explains results and does not execute commands.")
        with st.form("career_request_form"):
            command = st.text_input("Career request", value="recommend jobs", max_chars=2000, key="career_request")
            execute = st.form_submit_button("Execute career request", disabled=not st.session_state["active_profile"].profile_id)
        if execute:
            st.session_state["dashboard_result"] = None
            st.session_state["result_signature"] = None
            st.session_state.pop("last_run", None)
            try:
                parse_request(command)
                saved = st.session_state["active_profile"]
                started = time.perf_counter()
                with st.spinner("Executing the saved profile's career request..."):
                    result = service.recommend(saved.profile_id, k=k, weeks=weeks, use_llm=use_llm, request=command)
                st.session_state["dashboard_result"] = result
                st.session_state["result_signature"] = profile_signature(saved, k=k, weeks=weeks, use_llm=use_llm)
                st.session_state["last_run"] = {"elapsed": time.perf_counter() - started, "status": result.status}
                st.rerun()
            except ValueError as error:
                st.error(markdown_text(str(error)))
            except DashboardError as error:
                st.error(markdown_text(str(error)))

    def feedback(profile_id, job_id, value):
        try:
            service.set_feedback(profile_id, job_id, value)
        except DashboardError as error:
            st.error(markdown_text(str(error)))
            return
        st.session_state["dashboard_result"] = None
        st.session_state["result_signature"] = None
        st.session_state.pop("last_run", None)
        st.session_state["feedback_pending_refresh"] = True
        toast("Feedback saved. Choose Save and recommend to apply it.",
              {1: ":material/thumb_up:", -1: ":material/thumb_down:"}.get(value, ":material/close:"))
        st.rerun()

    result = st.session_state.get("dashboard_result")
    showing_results = False
    with st.container(key="main-tabs"):
        matches_tab, assistant_tab = st.tabs([":material/work: Matches", ":material/forum: Career assistant"])
        with matches_tab:
            if result is not None:
                signature = profile_signature(st.session_state["active_profile"], k=k, weeks=weeks, use_llm=use_llm)
                if signature != st.session_state.get("result_signature"):
                    st.info("Recommendation settings changed. Save and recommend to refresh the results.",
                            icon=":material/sync_problem:")
                else:
                    st.session_state.pop("feedback_pending_refresh", None)
                    _render_last_run(st.session_state.get("last_run"))
                    if result.profile and result.profile.target_role != st.session_state["active_profile"].target_role:
                        st.text("Current request target role: " + str(result.profile.target_role) + ". Saved profile role is unchanged.")
                    render_results(result, on_feedback=feedback)
                    showing_results = True
            elif st.session_state.get("feedback_pending_refresh"):
                empty_state("refresh", "Feedback saved",
                            "Choose **Save and recommend** in your profile to see results that reflect it.", "feedback")
            elif st.session_state["active_profile"].profile_id:
                empty_state("travel_explore", "Ready when you are",
                            "Your profile is saved. Choose **Save and recommend** to rank 47k tech postings for you, "
                            "find your skill gaps, and build a learning roadmap.", "saved")
            else:
                empty_state("travel_explore", "Your matches will appear here",
                            "Pick a sample profile or fill in your own above, then choose **Save and recommend**. "
                            "You'll get ranked jobs with evidence, prioritized skill gaps, courses, and a weekly plan.",
                            "new")
        with assistant_tab:
            render_chat(service, st.session_state["active_profile"], k=k, weeks=weeks, use_llm=use_llm,
                        result=result, result_signature=st.session_state.get("result_signature"))

    stage = 2 if showing_results else (1 if st.session_state["active_profile"].profile_id else 0)
    with steps_slot.container():
        steps(stage)
    with summary_slot.container():
        _render_profile_summary(st.session_state["active_profile"])


def _render_delete_profile(service, by_id: dict, selected: str | None):
    """Delete the profile picked in the dropdown, or else the open one, without loading it first."""
    target_id = selected or st.session_state["active_profile"].profile_id
    if not target_id or target_id not in by_id:
        return
    target = by_id[target_id]
    name = f"{target.title or target.target_role or 'Profile'} ({target_id[:8]})"
    with st.expander("Delete a profile"):
        st.caption(f"Deletes **{markdown_text(name)}**, including extracted resume text, all its conversations, "
                   "and its job feedback. Other profiles are kept. Anonymous execution logs are retained. "
                   "This does not erase backups or SQLite free pages.")
        confirmed = st.checkbox("Delete this profile and its history", key=f"confirm_delete_{target_id}")
        if st.button("Delete saved profile", key="delete_profile", type="primary", disabled=not confirmed,
                     width="stretch"):
            try:
                service.delete_profile(target_id)
                st.session_state["profile_deleted"] = target_id
                st.session_state["dashboard_notice"] = f"Deleted {name}, with its conversations and feedback."
                st.rerun()
            except DashboardError as error:
                st.error(markdown_text(str(error)))


def _render_last_run(last_run):
    """Compact record of the latest pipeline run, kept after the rerun that collapses the profile."""
    if not last_run:
        return
    if last_run["status"] == "failed":
        label, state = "The pipeline could not produce recommendations", "error"
    else:
        partial = " (some steps incomplete)" if last_run["status"] == "partial" else ""
        label, state = f"Recommendations ready in {last_run['elapsed']:.1f} s{partial}", "complete"
    with st.status(label, state=state, expanded=False):
        st.caption(PIPELINE_STEPS)


def _render_profile_summary(profile: Profile, key: str = "card-active-profile"):
    """Sidebar card: which profile is active and whether it's saved. User text goes through st.text."""
    with st.container(border=True, key=key):
        st.caption("Active profile · " + ("saved" if profile.profile_id else "not saved yet"))
        st.text(profile.title or profile.target_role or "New profile")
        role = markdown_text(profile.target_role) if profile.target_role else "no target role yet"
        st.caption(f"{len(profile.skills)} skills · {role}")
