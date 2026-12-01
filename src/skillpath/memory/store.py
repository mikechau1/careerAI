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
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from skillpath.profile import Profile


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
        with self._connection() as connection:
            connection.execute("BEGIN")
            for statement in _SCHEMA:
                connection.execute(statement)

    @staticmethod
    def _require_profile(connection, profile_id: str) -> None:
        if connection.execute(
            "SELECT 1 FROM profiles WHERE profile_id = ?", (profile_id,)
        ).fetchone() is None:
            raise KeyError("unknown profile")

    @staticmethod
    def _require_session(connection, profile_id: str, session_id: str) -> None:
        if connection.execute(
            "SELECT 1 FROM sessions WHERE profile_id = ? AND session_id = ?",
            (profile_id, session_id),
        ).fetchone() is None:
            raise KeyError("unknown session for this profile")

    def save_profile(self, profile: Profile) -> Profile:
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

    def get_profile(self, profile_id: str) -> Profile | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM profiles WHERE profile_id = ?", (profile_id,)
            ).fetchone()
        return Profile(**json.loads(row["payload"])) if row else None

    def list_profiles(self) -> list[Profile]:
        """List local profiles for explicit selection; this is not authentication."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload FROM profiles ORDER BY created_at, profile_id"
            ).fetchall()
        return [Profile(**json.loads(row["payload"])) for row in rows]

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
        if not isinstance(content, str):
            raise ValueError("content must be a string")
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

    def get_messages(self, profile_id: str, session_id: str) -> list[ChatMessage]:
        with self._connection() as connection:
            self._require_session(connection, profile_id, session_id)
            rows = connection.execute(
                """SELECT * FROM messages WHERE profile_id = ? AND session_id = ?
                   ORDER BY message_id""",
                (profile_id, session_id),
            ).fetchall()
        return [ChatMessage(**dict(row)) for row in rows]

    def set_job_feedback(self, profile_id: str, job_id: str, value: int) -> None:
        """Set the latest thumb: +1 (up) or -1 (down), across this profile's sessions."""
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("feedback must be integer +1 or -1")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a nonempty string")
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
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
        with self._connection() as connection:
            self._require_profile(connection, profile_id)
            connection.execute(
                "DELETE FROM job_feedback WHERE profile_id = ? AND job_id = ?",
                (profile_id, job_id),
            )
