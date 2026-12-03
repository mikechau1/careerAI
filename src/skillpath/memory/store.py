"""SQLite memory independent of the UI, agents, and recommendation algorithms.

Usage (initialization is automatic and safe to repeat)::

    store = MemoryStore()  # defaults to skillpath.config.DB_PATH
    saved = store.save_profile(Profile(skills=["Python"]))
    session = store.create_session(saved.profile_id)
    store.add_message(saved.profile_id, session.session_id, "user", "Find jobs")
    store.set_job_feedback(saved.profile_id, "job-123", 1)
    feedback = store.get_job_feedback(saved.profile_id)
    # hybrid.recommend(saved, feedback=feedback)

Keep the returned profile_id/session_id in Streamlit session state. A new store
can reload the profile and messages using those IDs after a rerun or restart.
list_profiles() supports explicit local profile selection after session state is
lost. IDs provide data scoping, not authentication or access control.

Each operation opens and closes its own connection, enabling reuse across
Streamlit threads without sharing SQLite connections. Writes are transactional;
initialization creates no files on import. Only file-backed databases are
supported. No raw resume uploads, model caches, or graph checkpoints are stored.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from skillpath.profile import Profile
from skillpath.validation import MAX_FEEDBACK, MAX_MESSAGE, identifier, profile_feedback_signature, text, validate_profile


@dataclass(frozen=True)
class Session:
    session_id: str
    profile_id: str
    created_at: str


@dataclass(frozen=True)
class ChatMessage:
    message_id: int
    profile_id: str
    session_id: str
    role: str
    content: str
    created_at: str


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS profiles (
        profile_id TEXT PRIMARY KEY NOT NULL,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY NOT NULL,
        profile_id TEXT NOT NULL REFERENCES profiles(profile_id),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        UNIQUE(profile_id, session_id)
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        message_id INTEGER PRIMARY KEY AUTOINCREMENT,
        profile_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('system', 'user', 'assistant', 'tool')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        FOREIGN KEY(profile_id, session_id) REFERENCES sessions(profile_id, session_id)
    )""",
    """CREATE INDEX IF NOT EXISTS messages_by_session
        ON messages(profile_id, session_id, message_id)""",
    """CREATE TABLE IF NOT EXISTS job_feedback (
        profile_id TEXT NOT NULL REFERENCES profiles(profile_id),
        job_id TEXT NOT NULL,
        value INTEGER NOT NULL CHECK(value IN (-1, 1)),
        PRIMARY KEY(profile_id, job_id)
    )""",
)


class MemoryStore:
    """File-backed memory. Unknown owners/sessions raise KeyError.

    get_profile() returns None for an unknown ID. save_profile() returns a new
    Profile with its durable ID, leaving the supplied object unchanged. Reuse
    that ID on subsequent saves to update the profile without losing its history.
    Timestamps are UTC; messages are ordered by their database insertion IDs.
    """

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            from skillpath.config import DB_PATH

            db_path = DB_PATH
        if not str(db_path) or str(db_path) == ":memory:":
            raise ValueError("MemoryStore requires a file-backed database path")
        self.db_path = Path(db_path).expanduser().resolve()
        self.initialize()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create missing tables/indexes atomically, preserving existing data."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Restrict new databases without changing permissions on an existing file.
        try:
            descriptor = os.open(self.db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with self._connection() as connection:
            connection.execute("BEGIN")
            for statement in _SCHEMA:
                connection.execute(statement)

    @staticmethod
    def _require_profile(connection, profile_id: str) -> None:
        identifier(profile_id, "profile ID")
        if connection.execute(
            "SELECT 1 FROM profiles WHERE profile_id = ?", (profile_id,)
        ).fetchone() is None:
            raise KeyError("unknown profile")

    @staticmethod
    def _require_session(connection, profile_id: str, session_id: str) -> None:
        identifier(profile_id, "profile ID")
        identifier(session_id, "session ID")
        if connection.execute(
            "SELECT 1 FROM sessions WHERE profile_id = ? AND session_id = ?",
            (profile_id, session_id),
        ).fetchone() is None:
            raise KeyError("unknown session for this profile")

    def save_profile(self, profile: Profile) -> Profile:
        validate_profile(profile)
        saved = replace(
            profile, profile_id=uuid4().hex if profile.profile_id is None else profile.profile_id
        )
        if not isinstance(saved.profile_id, str) or not saved.profile_id.strip():
            raise ValueError("profile_id must be a nonempty string")
        payload = json.dumps(asdict(saved), ensure_ascii=False, allow_nan=False)
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO profiles(profile_id, payload) VALUES (?, ?)
                   ON CONFLICT(profile_id) DO UPDATE SET payload = excluded.payload""",
                (saved.profile_id, payload),
            )
        return saved

    def delete_profile(self, profile_id: str) -> None:
        """Atomically delete this profile, its sessions/messages, and its feedback.

        Does not erase SQLite free pages, OS backups, or other browser sessions.
        Anonymous execution metadata contains no profile IDs and is retained.
        """
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_profile(connection, profile_id)
            for table in ("messages", "job_feedback", "sessions", "profiles"):
                connection.execute(f"DELETE FROM {table} WHERE profile_id = ?", (profile_id,))

    def get_profile(self, profile_id: str) -> Profile | None:
        identifier(profile_id, "profile ID")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM profiles WHERE profile_id = ?", (profile_id,)
            ).fetchone()
        return validate_profile(Profile(**json.loads(row["payload"]))) if row else None

    def list_profiles(self) -> list[Profile]:
        """List local profiles for explicit selection; this is not authentication."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload FROM profiles ORDER BY created_at, profile_id"
            ).fetchall()
        return [validate_profile(Profile(**json.loads(row["payload"]))) for row in rows]

    def create_session(self, profile_id: str) -> Session:
        session_id = uuid4().hex
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
            connection.execute(
                "INSERT INTO sessions(session_id, profile_id) VALUES (?, ?)",
                (session_id, profile_id),
            )
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return Session(**dict(row))

    def list_sessions(self, profile_id: str) -> list[Session]:
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
            rows = connection.execute(
                "SELECT * FROM sessions WHERE profile_id = ? ORDER BY created_at, session_id",
                (profile_id,),
            ).fetchall()
        return [Session(**dict(row)) for row in rows]

    def add_message(self, profile_id: str, session_id: str, role: str, content: str) -> ChatMessage:
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("role must be system, user, assistant, or tool")
        text(content, "message content", MAX_MESSAGE)
        with self._connection() as connection:
            self._require_session(connection, profile_id, session_id)
            cursor = connection.execute(
                "INSERT INTO messages(profile_id, session_id, role, content) VALUES (?, ?, ?, ?)",
                (profile_id, session_id, role, content),
            )
            row = connection.execute(
                "SELECT * FROM messages WHERE message_id = ?", (cursor.lastrowid,)
            ).fetchone()
        return ChatMessage(**dict(row))

    def append_chat_turn(self, profile_id: str, session_id: str, question: str, answer: str, *,
                         expected_last_message_id: int | None, pending_user_message_id: int | None = None,
                         expected_storage_signature: str | None = None) -> None:
        """Atomically append a turn if history has not changed since it was read.

        An optional pending user ID supports recovery of old interrupted turns.
        Concurrent writers with an outdated tail are rejected instead of interleaved.
        """
        text(question, "question", MAX_MESSAGE, nonempty=True)
        text(answer, "answer", MAX_MESSAGE, nonempty=True)
        for value in (expected_last_message_id, pending_user_message_id):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("message IDs must be positive integers")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_session(connection, profile_id, session_id)
            if expected_storage_signature is not None:
                payload = connection.execute("SELECT payload FROM profiles WHERE profile_id = ?", (profile_id,)).fetchone()[0]
                profile = validate_profile(Profile(**json.loads(payload)))
                feedback = dict(connection.execute("SELECT job_id, value FROM job_feedback WHERE profile_id = ?", (profile_id,)))
                if profile_feedback_signature(profile, feedback) != expected_storage_signature:
                    raise ValueError("profile or feedback changed; reload before retrying")
            count = connection.execute("SELECT COUNT(*) FROM messages WHERE profile_id = ? AND session_id = ?",
                                       (profile_id, session_id)).fetchone()[0]
            if count + (1 if pending_user_message_id is not None else 2) > 201:
                raise ValueError("conversation message limit reached; start a new session")
            last = connection.execute(
                "SELECT * FROM messages WHERE profile_id = ? AND session_id = ? ORDER BY message_id DESC LIMIT 1",
                (profile_id, session_id),
            ).fetchone()
            if (last["message_id"] if last else None) != expected_last_message_id:
                raise ValueError("conversation changed; reload before retrying")
            if pending_user_message_id is not None:
                if (last is None or last["message_id"] != pending_user_message_id or last["role"] != "user"
                        or last["content"] != question):
                    raise ValueError("pending message does not match")
            else:
                connection.execute("INSERT INTO messages(profile_id, session_id, role, content) VALUES (?, ?, 'user', ?)",
                                   (profile_id, session_id, question))
            connection.execute("INSERT INTO messages(profile_id, session_id, role, content) VALUES (?, ?, 'assistant', ?)",
                               (profile_id, session_id, answer))

    def get_messages(self, profile_id: str, session_id: str, *, limit: int | None = None) -> list[ChatMessage]:
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 1000):
            raise ValueError("message limit must be between 1 and 1000")
        with self._connection() as connection:
            self._require_session(connection, profile_id, session_id)
            rows = connection.execute(
                """SELECT * FROM messages WHERE profile_id = ? AND session_id = ?
                   ORDER BY message_id LIMIT ?""",
                (profile_id, session_id, limit if limit is not None else -1),
            ).fetchall()
        return [ChatMessage(**dict(row)) for row in rows]

    def set_job_feedback(self, profile_id: str, job_id: str, value: int) -> None:
        """Set the latest thumb: +1 (up) or -1 (down), across this profile's sessions."""
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("feedback must be integer +1 or -1")
        identifier(job_id, "job ID")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_profile(connection, profile_id)
            existing = connection.execute("SELECT 1 FROM job_feedback WHERE profile_id = ? AND job_id = ?", (profile_id, job_id)).fetchone()
            if existing is None:
                count = connection.execute("SELECT COUNT(*) FROM job_feedback WHERE profile_id = ?", (profile_id,)).fetchone()[0]
                if count >= MAX_FEEDBACK:
                    raise ValueError("feedback limit reached; clear older feedback first")
            connection.execute(
                """INSERT INTO job_feedback(profile_id, job_id, value) VALUES (?, ?, ?)
                   ON CONFLICT(profile_id, job_id) DO UPDATE SET value = excluded.value""",
                (profile_id, job_id, value),
            )

    def get_job_feedback(self, profile_id: str) -> dict[str, int]:
        """Return exactly the job_id -> +/-1 mapping HybridRecommender accepts."""
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
            rows = connection.execute(
                "SELECT job_id, value FROM job_feedback WHERE profile_id = ? ORDER BY job_id",
                (profile_id,),
            ).fetchall()
        return {row["job_id"]: row["value"] for row in rows}

    def clear_job_feedback(self, profile_id: str, job_id: str) -> None:
        """Reset a thumb to neutral by removing it; no zero values reach the hybrid."""
        identifier(job_id, "job ID")
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
            connection.execute(
                "DELETE FROM job_feedback WHERE profile_id = ? AND job_id = ?",
                (profile_id, job_id),
            )
