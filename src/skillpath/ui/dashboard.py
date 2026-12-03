"""Streamlit dashboard; all ranking and explanation work stays in existing agents."""

import streamlit as st

from skillpath.data.roles import ROLE_FAMILIES
from skillpath.profile import Profile
from skillpath.skills.taxonomy import load_taxonomy
from skillpath.ui.presentation import markdown_text, render_results
from skillpath.ui.services import DashboardError, DashboardService, artifact_status, profile_from_form, profile_signature
from skillpath.ui.chat import render_chat
from skillpath.agents.requests import parse_request


def create_service():
    return DashboardService()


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
    if st.session_state.pop("profile_deleted", False):
        _set_editor(Profile())
        st.session_state["saved_profile_selection"] = None
        st.session_state["chat_profile_id"] = None
        st.session_state["chat_session_id"] = None
        st.session_state["chat_conversation_selection"] = None
        st.session_state.pop("chat_unsent", None)
        st.session_state["resume_upload_generation"] = st.session_state.get("resume_upload_generation", 0) + 1
    if "active_profile" not in st.session_state:
        _set_editor(Profile())
    st.title("SkillPath AI")
    st.caption("Career recommendations, skill gaps, and a practical learning path. No paid API key required.")
    if "dashboard_notice" in st.session_state:
        st.success(markdown_text(st.session_state.pop("dashboard_notice")))

    readiness = artifact_status()
    with st.expander("Data readiness", expanded=not all(row["Present"] for row in readiness)):
        st.dataframe(readiness, hide_index=True)
        st.caption("These are file-presence checks. Job ranking also needs compatible indexes and the local embedding model.")
        if not all(row["Present"] for row in readiness):
            st.info("Some real-data artifacts are missing. Profile editing and saving still work; recommendations may be partial or unavailable.")
        st.text("Prepare annotated jobs/courses and M2 model artifacts using the repository README and data/README.md.")

    with st.sidebar:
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
        if st.button("Load profile", key="load_profile", disabled=selected is None):
            try:
                _set_editor(service.load_profile(selected))
            except DashboardError as error:
                st.error(markdown_text(str(error)))
        if st.button("New profile", key="new_profile"):
            _set_editor(Profile())
        st.subheader("Recommendation settings")
        k = st.slider("Number of jobs", 1, 20, 10, key="top_k")
        weeks = st.slider("Roadmap weeks", 4, 8, 6, key="plan_weeks")
        use_llm = st.checkbox("Use configured LLM for explanations", value=False, key="use_llm",
                                 help="Optional. Uses existing provider configuration; falls back to evidence-based explanations on failure.")

    with st.expander("Import a resume (optional)"):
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

    st.subheader("Your career profile")
    active = st.session_state["active_profile"]
    if active.profile_id:
        st.text("Editing saved profile: " + active.profile_id[:8])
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
    with st.form("career_profile"):
        st.text_input("Current title or profile label", key="edit_title", max_chars=150)
        st.multiselect("Skills", skill_options, key="edit_skills")
        st.selectbox("Target role", roles, key="edit_role", format_func=lambda value: value or "Choose a target role")
        st.number_input("Years of experience (optional)", min_value=0.0, max_value=60.0, step=0.5,
                          value=None, key="edit_years")
        st.selectbox("Highest degree (optional)", degrees, key="edit_degree", format_func=lambda value: value or "Not specified")
        st.text_area("Experience, interests, and goals", key="edit_context", height=160, max_chars=20000,
                       help="Describe work experience, areas you want to explore, or review extracted resume text.")
        save = st.form_submit_button("Save profile")
        run = st.form_submit_button("Save and recommend", type="primary")
    if save or run:
        # Never leave an old profile/settings result visible after a submitted edit.
        st.session_state["dashboard_result"] = None
        try:
            profile = profile_from_form(skills=st.session_state["edit_skills"], context=st.session_state["edit_context"],
                                        target_role=st.session_state["edit_role"], title=st.session_state["edit_title"],
                                        years=st.session_state["edit_years"], degree=st.session_state["edit_degree"], previous=active)
            saved = service.save_profile(profile)
            st.session_state["active_profile"] = saved
            st.success("Profile saved locally.")
            if run:
                with st.spinner("Finding jobs, analyzing skill gaps, and building your learning path..."):
                    result = service.recommend(saved.profile_id, k=k, weeks=weeks, use_llm=use_llm)
                st.session_state["dashboard_result"] = result
                st.session_state["result_signature"] = profile_signature(saved, k=k, weeks=weeks, use_llm=use_llm)
        except DashboardError as error:
            st.error(markdown_text(str(error)))

    with st.sidebar:
        active_id = st.session_state["active_profile"].profile_id
        if active_id:
            with st.expander("Delete local profile"):
                st.caption("Deletes this saved profile (including extracted resume text), all its conversations, "
                           "and its job feedback. Other profiles are preserved. Anonymous execution logs are retained. "
                           "This does not erase backups or SQLite free pages.")
                confirmed = st.checkbox("Delete this profile and its history", key=f"confirm_delete_{active_id}")
                if st.button("Delete saved profile", key="delete_profile", disabled=not confirmed):
                    try:
                        service.delete_profile(active_id)
                        st.session_state["profile_deleted"] = True
                        st.session_state["dashboard_notice"] = "Local profile, conversations, and feedback deleted."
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
            try:
                parse_request(command)
                saved = st.session_state["active_profile"]
                with st.spinner("Executing the saved profile's career request..."):
                    result = service.recommend(saved.profile_id, k=k, weeks=weeks, use_llm=use_llm, request=command)
                st.session_state["dashboard_result"] = result
                st.session_state["result_signature"] = profile_signature(saved, k=k, weeks=weeks, use_llm=use_llm)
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
        st.session_state["dashboard_notice"] = "Feedback saved. Run recommendations again to apply it."
        st.rerun()

    result = st.session_state.get("dashboard_result")
    if result is not None:
        signature = profile_signature(st.session_state["active_profile"], k=k, weeks=weeks, use_llm=use_llm)
        if signature != st.session_state.get("result_signature"):
            st.info("Recommendation settings changed. Save and recommend to refresh the results.")
        else:
            if result.profile and result.profile.target_role != st.session_state["active_profile"].target_role:
                st.text("Current request target role: " + str(result.profile.target_role) + ". Saved profile role is unchanged.")
            render_results(result, on_feedback=feedback)
    else:
        st.info("Create or load a profile, then choose Save and recommend to run the real-data pipeline.")
    render_chat(service, st.session_state["active_profile"], k=k, weeks=weeks, use_llm=use_llm,
                result=result, result_signature=st.session_state.get("result_signature"))
