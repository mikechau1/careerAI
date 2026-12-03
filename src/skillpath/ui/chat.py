"""Streamlit conversation UI: safe text, explicit sessions, and stale-context gates.

Rendered inside the "Career assistant" tab as a two-column workspace:
  left   the conversation (welcome card, messages, retry prompts, inline chat input)
  right  what the assistant can see, saved conversations, and suggested questions
"""

import streamlit as st

from skillpath.agents.guardrails import safe_url
from skillpath.ui.presentation import markdown_text
from skillpath.ui.services import DashboardError
from skillpath.ui.theme import empty_state

# One click sends the question, exactly as if it had been typed.
SUGGESTIONS = ("Explain jobs", "What about the second one?", "Show its score", "Which skill gaps matter?",
               "Explain week 2", "Which tools were used?")

WELCOME = """### :material/forum: Ask about your results
I explain the jobs, skill gaps, courses, and weekly roadmap from your latest run, and cite the
evidence behind every answer. Try *"Explain jobs"*, then follow up with *"What about the second one?"*

I don't run new recommendations or change your profile. Use the profile and **Save and recommend** for that."""


def _queue_suggestion():
    st.session_state["chat_queued"] = st.session_state.get("chat_suggestion")
    st.session_state["chat_suggestion"] = None  # reset, so the same chip can be clicked again


def render_chat(service, profile, *, k, weeks, use_llm, result=None, result_signature=None):
    profile_id = profile.profile_id if profile else None
    if st.session_state.get("chat_profile_id") != profile_id:
        st.session_state["chat_profile_id"] = profile_id
        st.session_state["chat_session_id"] = None
        st.session_state["chat_conversation_selection"] = None
        st.session_state.pop("chat_unsent", None)
    if not profile_id:
        empty_state("forum", "Your career assistant",
                    "Ask follow-up questions about your matches, skill gaps, courses, and roadmap, with evidence "
                    "for every answer. Save a profile (or start from a sample) to begin.", "assistant")
        st.info("Save or load a profile to use persistent chat.")
        st.chat_input("Save a profile first", key="career_chat_input", disabled=True)
        return
    try:
        conversations = service.conversations()
        context = conversations.context(profile_id, k=k, weeks=weeks, use_llm=use_llm,
                                        result=result, result_signature=result_signature)
        sessions = conversations.sessions(profile_id)
        by_id = {session.session_id: session for session in sessions}
        if st.session_state.get("chat_conversation_selection") not in by_id:
            st.session_state["chat_conversation_selection"] = None
        session_id = st.session_state.get("chat_session_id")
        history = conversations.history(profile_id, session_id) if session_id else []
        current = conversations.is_current(context, session_id) if session_id else True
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

        convo_col, side_col = st.columns([2.3, 1], gap="large")

        # ---------- side panel ----------
        with side_col:
            with st.container(border=True, key="card-assistant-context"):
                st.caption(":material/visibility: What the assistant can see")
                st.text(profile.title or profile.target_role or "Saved profile")
                if context.result is not None:
                    r = context.result
                    st.caption(f"Latest results: {len(r.jobs)} jobs · {len(r.gaps)} skill gaps · {len(r.courses)} courses")
                else:
                    st.caption("No current results yet. Run Save and recommend for grounded answers.")
                if context.warning:
                    st.info(markdown_text(context.warning))
            with st.container(border=True, key="card-assistant-history"):
                st.caption(":material/history: Conversations")
                selected = st.selectbox("Saved conversation", [None, *by_id], key="chat_conversation_selection",
                                        format_func=lambda value: "Select a conversation" if value is None else
                                        f"{by_id[value].created_at} (UTC) · {value[:8]}")
                if st.button("Open conversation", key="open_conversation", disabled=selected is None,
                             icon=":material/history:", width="stretch"):
                    # The service verifies ownership on every history read and write.
                    conversations.history(profile_id, selected)
                    st.session_state["chat_session_id"] = selected
                    st.rerun()
                if st.button("New conversation", key="new_conversation", icon=":material/add_comment:", width="stretch"):
                    st.session_state["chat_session_id"] = conversations.start_session(context).session_id
                    st.rerun()
            st.pills("Suggested questions", SUGGESTIONS, key="chat_suggestion", on_change=_queue_suggestion,
                     selection_mode="single", disabled=not current or pending)
            st.caption("Messages are saved in the existing local SQLite store. After a restart, load a saved profile "
                       "and conversation. Historical answers are not treated as fresh recommendation evidence.")

        # ---------- conversation ----------
        with convo_col:
            if "chat_notice" in st.session_state:
                st.error(markdown_text(st.session_state.pop("chat_notice")))
            if not current:
                st.warning("This is read-only history from earlier profile, settings, feedback, or recommendation context. "
                           "Start a new conversation to discuss current results.")
            elif context.result is None and history:
                st.info("No current recommendation context is loaded. Run Save and recommend for grounded result follow-ups.")
            if not history:
                with st.container(border=True, key="card-assistant-welcome"):
                    st.markdown(WELCOME)
                    if context.result is None:
                        st.info("Run **Save and recommend** first, so there are results to explain.",
                                icon=":material/info:")
            for message in history:
                with st.chat_message(message.role):
                    st.text(message.text)
                    reply = message.reply
                    links = [(link.label, safe_url(link.url)) for link in (reply.links if reply else ())]
                    links = [(text, url) for text, url in links if url]
                    if reply and (reply.citations or links):
                        # Collapsed so the answer stays readable; every citation and link is one click away
                        summary = f"Sources ({len(reply.citations)})" + (f" · {len(links)} links" if links else "")
                        with st.expander(summary, icon=":material/source:"):
                            for citation in reply.citations:
                                st.text(f"Evidence: {citation.evidence_id}\nSource: {citation.source}")
                            for text, url in links:
                                st.text(text)
                                st.link_button("Open supplied chat source", url, icon=":material/open_in_new:",
                                               type="tertiary")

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
            queued = st.session_state.pop("chat_queued", None)
            question = st.chat_input("Ask about your current career results", key="career_chat_input",
                                     disabled=not current or pending, max_chars=2000)
            question = question or (queued if current and not pending else None)
            if question:
                with st.spinner("Explaining the available career results..."):
                    send(question)
    except DashboardError as error:
        st.error(markdown_text(str(error)))
