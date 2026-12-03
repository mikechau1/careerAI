"""Session-aware conversations using only the existing M3-01 MemoryStore.

Session system messages hold a versioned context digest; assistant messages hold
versioned reply JSON with display text, citations, links, and structured focus.
No schema changes or recommendation snapshots are persisted. Historical prose
is display-only. Old/foreign context can be read but never used for new answers.
"""

from dataclasses import asdict, dataclass
import hashlib
import json

from skillpath.agents.conversation import ChatCitation, ChatFocus, ChatLink, ChatReply, answer_question
from skillpath.agents.guardrails import safe_url
from skillpath.agents.state import WorkflowResult
from skillpath.memory import MemoryStore
from skillpath.ui.services import DashboardError, profile_signature
from skillpath.validation import MAX_MESSAGE, profile_feedback_signature, text, validate_options


_SESSION_TYPE = "skillpath.chat.session.v1"
_REPLY_TYPE = "skillpath.chat.reply.v1"


class ChatError(DashboardError):
    pass


@dataclass(frozen=True)
class ChatContext:
    profile_id: str
    k: int
    weeks: int
    use_llm: bool
    result: WorkflowResult | None
    result_signature: str | None
    signature: str
    warning: str | None = None
    storage_signature: str | None = None


@dataclass(frozen=True)
class ChatMessageView:
    message_id: int
    role: str
    text: str
    reply: ChatReply | None = None


def _decode_reply(content):
    try:
        if not isinstance(content, str) or len(content) > MAX_MESSAGE:
            return None
        data = json.loads(content)
        if data.get("type") != _REPLY_TYPE or not isinstance(data["text"], str):
            return None
        raw_focus = data.get("focus")
        focus = ChatFocus(**raw_focus) if isinstance(raw_focus, dict) else None
        if focus and (focus.topic not in {"jobs", "gaps", "courses", "roadmap", "tools"}
                      or (focus.item_id is not None and not isinstance(focus.item_id, str))):
            focus = None
        citations = tuple(ChatCitation(**c) for c in data.get("citations", [])
                          if isinstance(c.get("evidence_id"), str) and isinstance(c.get("source"), str))
        links = tuple(ChatLink(link["label"], link["url"]) for link in data.get("links", [])
                      if isinstance(link.get("label"), str) and safe_url(link.get("url")))
        return ChatReply(data["text"], focus, citations, links)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


class ChatService:
    def __init__(self, store: MemoryStore):
        self.store = store
        self._active_contexts = {}  # ephemeral per-browser guard; durable bindings remain in MemoryStore

    def context(self, profile_id, *, k=10, weeks=6, use_llm=False, result=None, result_signature=None) -> ChatContext:
        try:
            validate_options(k=k, weeks=weeks)
            if type(use_llm) is not bool:
                raise ValueError("invalid provider option")
            profile = self.store.get_profile(profile_id)
            if profile is None:
                raise ChatError("Save or load an existing profile before using persistent chat.")
            feedback = self.store.get_job_feedback(profile_id)
            receipt = profile_signature(profile, k=k, weeks=weeks, use_llm=use_llm)
            warning = None
            if result is not None and (not isinstance(result, WorkflowResult) or result.profile is None
                    or result.profile.profile_id != profile_id or result_signature != receipt or result.feedback != feedback):
                result = None
                warning = "Recommendation context changed. Use Save and recommend before asking about updated results."
            payload = {"profile_settings": receipt, "feedback": feedback,
                       "result": result.to_dict() if result is not None else None}
            signature = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            self._active_contexts[profile_id] = signature
            return ChatContext(profile_id, k, weeks, use_llm, result, result_signature, signature, warning,
                               profile_feedback_signature(profile, feedback))
        except ChatError:
            raise
        except Exception as error:
            raise ChatError("Conversation context could not be read. Check local storage and reload the profile.") from error

    def _fresh(self, context):
        active = self._active_contexts.get(context.profile_id)
        if active is not None and active != context.signature:
            raise ChatError("The active conversation context changed. Start a new conversation for current results.")
        current = self.context(context.profile_id, k=context.k, weeks=context.weeks, use_llm=context.use_llm,
                               result=context.result, result_signature=context.result_signature)
        if current.signature != context.signature:
            raise ChatError("The profile, feedback, settings, or recommendations changed. Reload chat and start a new conversation.")

    def sessions(self, profile_id):
        try:
            return self.store.list_sessions(profile_id)
        except Exception as error:
            raise ChatError("Conversations could not be listed. Check local storage access.") from error

    def start_session(self, context: ChatContext):
        self._fresh(context)
        try:
            session = self.store.create_session(context.profile_id)
            self.store.add_message(context.profile_id, session.session_id, "system",
                                   json.dumps({"type": _SESSION_TYPE, "signature": context.signature}))
            return session
        except Exception as error:
            raise ChatError("A conversation could not be started. Check local storage access.") from error

    def _messages(self, profile_id, session_id):
        try:
            messages = self.store.get_messages(profile_id, session_id, limit=202)
            if len(messages) > 201:
                raise ChatError("This conversation exceeds the chat history limit. Start a new conversation; stored history is retained.")
            return messages
        except ChatError:
            raise
        except Exception as error:
            raise ChatError("This conversation could not be loaded for the selected profile.") from error

    @staticmethod
    def _signature(messages):
        if messages and messages[0].role == "system":
            try:
                data = json.loads(messages[0].content)
                if data.get("type") == _SESSION_TYPE and isinstance(data.get("signature"), str):
                    return data["signature"]
            except (ValueError, TypeError, AttributeError):
                pass
        return None

    def is_current(self, context: ChatContext, session_id: str):
        return self._signature(self._messages(context.profile_id, session_id)) == context.signature

    def history(self, profile_id, session_id) -> list[ChatMessageView]:
        visible = []
        for message in self._messages(profile_id, session_id):
            if message.role not in {"user", "assistant"}:
                continue
            reply = _decode_reply(message.content) if message.role == "assistant" else None
            visible.append(ChatMessageView(message.message_id, message.role, reply.text if reply else message.content, reply))
        return visible

    def send(self, context: ChatContext, session_id: str, question: str) -> ChatReply:
        """Persist a turn atomically; reject stale concurrent tails and recover legacy pending turns."""
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ChatError("Use a nonempty chat message of at most 2,000 characters.")
        try:
            text(question, "chat message", 2000, nonempty=True)
        except ValueError as error:
            raise ChatError("Use readable text without null characters.") from error
        self._fresh(context)
        messages = self._messages(context.profile_id, session_id)
        if self._signature(messages) != context.signature:
            raise ChatError("This conversation belongs to earlier context. Start a new conversation for current results.")
        history = self.history(context.profile_id, session_id)
        pending = bool(history and history[-1].role == "user")
        if pending and history[-1].text != question:
            raise ChatError("Retry the last unanswered message or start a new conversation before sending another question.")
        previous = next((m for m in reversed(history) if m.role == "assistant"), None)
        focus = previous.reply.focus if previous and previous.reply else None
        reply = answer_question(question, context.result, focus=focus)
        self._fresh(context)
        try:
            self.store.append_chat_turn(context.profile_id, session_id, question,
                json.dumps({"type": _REPLY_TYPE, **asdict(reply)}, ensure_ascii=False),
                expected_last_message_id=messages[-1].message_id if messages else None,
                pending_user_message_id=history[-1].message_id if pending else None,
                expected_storage_signature=context.storage_signature)
        except ValueError as error:
            raise ChatError("Conversation history changed or a message exceeded its limit. Reload or start a new conversation.") from error
        except Exception as error:
            raise ChatError("The chat turn could not be saved. Reload history before retrying; no partial new turn is committed.") from error
        return reply
