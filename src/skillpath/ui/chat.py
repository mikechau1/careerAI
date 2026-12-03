"""Streamlit conversation UI: safe text, explicit sessions, and stale-context gates."""

import streamlit as st

from skillpath.agents.guardrails import safe_url
from skillpath.ui.presentation import markdown_text
from skillpath.ui.services import DashboardError


def render_chat(service, profile, *, k, weeks, use_llm, result=None, result_signature=None):
    st.divider()
    st.subheader("Career assistant")
    st.caption("Ask about existing jobs, skill gaps, courses, or roadmap weeks. Chat does not run recommendations or edit profiles/feedback.")
    st.caption("Chat uses the saved profile and completed recommendation context; unsaved profile-form edits are not applied.")
    profile_id = profile.profile_id if profile else None
    if st.session_state.get("chat_profile_id") != profile_id:
        st.session_state["chat_profile_id"] = profile_id
        st.session_state["chat_session_id"] = None
        st.session_state["chat_conversation_selection"] = None
        st.session_state.pop("chat_unsent", None)
    if not profile_id:
        st.info("Save or load a profile to use persistent chat.")
        st.chat_input("Save a profile first", key="career_chat_input", disabled=True)
        return
    if "chat_notice" in st.session_state:
        st.error(markdown_text(st.session_state.pop("chat_notice")))
    try:
        conversations = service.conversations()
        context = conversations.context(profile_id, k=k, weeks=weeks, use_llm=use_llm,
                                        result=result, result_signature=result_signature)
        sessions = conversations.sessions(profile_id)
        if context.warning:
            st.info(markdown_text(context.warning))
        by_id = {session.session_id: session for session in sessions}
        if st.session_state.get("chat_conversation_selection") not in by_id:
            st.session_state["chat_conversation_selection"] = None
        selected = st.selectbox("Saved conversation", [None, *by_id], key="chat_conversation_selection",
                                format_func=lambda value: "Select a conversation" if value is None else
                                f"{by_id[value].created_at} (UTC) · {value[:8]}")
        if st.button("Open conversation", key="open_conversation", disabled=selected is None):
            # The service verifies ownership on every history read and write.
            conversations.history(profile_id, selected)
            st.session_state["chat_session_id"] = selected
            st.rerun()
        if st.button("New conversation", key="new_conversation"):
            st.session_state["chat_session_id"] = conversations.start_session(context).session_id
            st.rerun()
        session_id = st.session_state.get("chat_session_id")
        history = conversations.history(profile_id, session_id) if session_id else []
        current = conversations.is_current(context, session_id) if session_id else True
        if not current:
            st.warning("This is read-only history from earlier profile, settings, feedback, or recommendation context. "
                       "Start a new conversation to discuss current results.")
        elif context.result is None:
            st.info("No current recommendation context is loaded. Run Save and recommend for grounded result follow-ups.")
        st.caption("Messages are saved in the existing local SQLite store. After a restart, load a saved profile and conversation. "
                   "Historical answers are not treated as fresh recommendation evidence.")
        for message in history:
            with st.chat_message(message.role):
                st.text(message.text)
                if message.reply:
                    for citation in message.reply.citations:
                        st.text(f"Evidence: {citation.evidence_id}\nSource: {citation.source}")
                    for link in message.reply.links:
                        url = safe_url(link.url)
                        if url:
                            st.text(link.label)
                            st.link_button("Open supplied chat source", url)
        pending = bool(history and history[-1].role == "user")

        def send(question):
            nonlocal session_id
            try:
                if not question.strip():
                    raise DashboardError("Enter a nonempty career question.")
                if session_id is None:
                    session_id = conversations.start_session(context).session_id
                    st.session_state["chat_session_id"] = session_id
                conversations.send(context, session_id, question)
                st.session_state.pop("chat_unsent", None)
            except DashboardError as error:
                st.session_state["chat_notice"] = str(error)
                st.session_state["chat_unsent"] = {"question": question, "session_id": session_id, "signature": context.signature}
            st.rerun()

        draft = st.session_state.get("chat_unsent")
        if draft and (draft["session_id"] != session_id or draft["signature"] != context.signature):
            st.session_state.pop("chat_unsent", None)
            draft = None
        if draft and not pending:
            st.info("The last message was not saved. You can retry it without retyping.")
            st.text(draft["question"])
            if st.button("Retry unsaved message", key="retry_unsaved_chat", disabled=not current):
                send(draft["question"])
        if pending:
            st.info("The last message has no saved reply. Retry it or start a new conversation.")
            if st.button("Retry pending response", key="retry_chat", disabled=not current):
                send(history[-1].text)
        st.caption("Examples: Explain jobs · What about the second one? · Show its score · Which skill gaps matter? · Explain week 2 · Which tools were used?")
        question = st.chat_input("Ask about your current career results", key="career_chat_input", disabled=not current or pending,
                                 max_chars=2000)
        if question:
            with st.spinner("Explaining the available career results..."):
                send(question)
    except DashboardError as error:
        st.error(markdown_text(str(error)))
