"""Dashboard adapters around existing profiles, SQLite, parsing, and orchestration.

Construction/startup never creates a database. Saving explicitly creates local
memory if needed. No recommendation results are cached across users. A service
belongs to one Streamlit session; only its compiled runners are reused.
"""

import math
from dataclasses import asdict, replace
import json
from pathlib import Path
import io

from skillpath.agents import CareerOrchestrator
from skillpath.agents.explainer import Explainer
from skillpath.agents.state import WorkflowResult
from skillpath.config import CHROMA_DIR, DATA_DIR, DB_PATH, PROCESSED_DIR
from skillpath.data.roles import ROLE_FAMILIES
from skillpath.memory import MemoryStore
from skillpath.profile import Profile
from skillpath.resume import parse_resume, read_resume
from skillpath.validation import MAX_SKILLS, text as validate_text, validate_options, validate_profile


class DashboardError(Exception):
    """An actionable UI message, without raw exceptions, paths, or credentials."""


def profile_from_form(*, skills, context, target_role, title="", years=None, degree=None,
                      previous: Profile | None = None) -> Profile:
    """Map UI values onto the existing Profile; context includes experience/interests."""
    if not isinstance(target_role, str) or target_role not in {name for name, _ in ROLE_FAMILIES}:
        raise DashboardError("Select a target role before saving.")
    if not isinstance(context, str) or len(context) > 20000:
        raise DashboardError("Keep experience, interests, and resume context within 20,000 characters.")
    if not isinstance(skills, list) or len(skills) > MAX_SKILLS or any(not isinstance(s, str) or not s.strip() for s in skills):
        raise DashboardError("Select skills from the available list.")
    if not skills and not context.strip():
        raise DashboardError("Add skills or describe your experience and interests.")
    if years is not None and (isinstance(years, bool) or not isinstance(years, (int, float))
                              or not 0 <= years <= 60 or not math.isfinite(years)):
        raise DashboardError("Experience must be between 0 and 60 years, or left blank.")
    previous = previous if previous is not None else Profile()
    try:
        validate_profile(previous)
        validate_text(title, "title", 150)
        result = replace(previous, skills=list(dict.fromkeys(skills)), text=context.strip(), target_role=target_role,
                   title=title.strip() or None, years_experience=float(years) if years is not None else None,
                   highest_degree=degree, skill_levels={s: level for s, level in previous.skill_levels.items() if s in skills})
        return validate_profile(result)
    except ValueError as error:
        raise DashboardError(str(error)) from error


def profile_signature(profile: Profile, *, k: int, weeks: int, use_llm: bool) -> str:
    return json.dumps({"profile": asdict(profile), "k": k, "weeks": weeks, "use_llm": use_llm}, sort_keys=True)


def artifact_status() -> list[dict]:
    """Presence checks only; they do not promise model/index compatibility."""
    paths = {"Annotated jobs": PROCESSED_DIR / "jobs.parquet", "Annotated courses": PROCESSED_DIR / "courses.parquet",
             "TF-IDF model": DATA_DIR / "models" / "tfidf.joblib", "Chroma index": CHROMA_DIR / "chroma.sqlite3"}
    return [{"Artifact": label, "Present": path.is_file()} for label, path in paths.items()]


class DashboardService:
    def __init__(self, *, db_path: str | Path | None = None, store: MemoryStore | None = None, runner_factory=None):
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self._store = store
        self._runner_factory = runner_factory if runner_factory is not None else CareerOrchestrator
        self._runners = {}
        self._conversations = None

    def _memory(self):
        if self._store is None:
            self._store = MemoryStore(self.db_path)
        return self._store

    def list_profiles(self) -> list[Profile]:
        try:
            if self._store is None and not self.db_path.exists():
                return []
            return self._memory().list_profiles()
        except Exception as error:
            raise DashboardError("Saved profiles could not be read. Check local storage access.") from error

    def load_profile(self, profile_id: str) -> Profile:
        try:
            profile = self._memory().get_profile(profile_id)
        except Exception as error:
            raise DashboardError("This profile could not be loaded. Check local storage access.") from error
        if profile is None:
            raise DashboardError("This saved profile no longer exists. Select another profile or start a new one.")
        return profile

    def save_profile(self, profile: Profile) -> Profile:
        try:
            return self._memory().save_profile(profile)
        except Exception as error:
            raise DashboardError("The profile could not be saved. Check local storage access.") from error

    def delete_profile(self, profile_id: str) -> None:
        try:
            self._memory().delete_profile(profile_id)
            self._conversations = None
        except Exception as error:
            raise DashboardError("The profile could not be deleted. Reload profiles and check local storage access.") from error

    def import_resume(self, data: bytes, filename: str, *, previous: Profile | None = None) -> Profile:
        if not isinstance(data, bytes):
            raise DashboardError("Upload a PDF or UTF-8 text file.")
        if len(data) > 5 * 1024 * 1024:
            raise DashboardError("Use a resume smaller than 5 MB.")
        try:
            validate_text(filename, "filename", 255, nonempty=True)
            extension = Path(filename).suffix.lower()
            if extension not in {".pdf", ".txt", ".md"}:
                raise ValueError("unsupported upload")
            if extension == ".pdf":
                if not data.startswith(b"%PDF-"):
                    raise ValueError("invalid PDF signature")
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(data))
                if reader.is_encrypted or len(reader.pages) > 20:
                    raise ValueError("encrypted or oversized PDF")
            else:
                decoded = data.decode("utf-8")
                validate_text(decoded, "resume text", 20000, nonempty=True)
                if data.startswith(b"%PDF-"):
                    raise ValueError("disguised PDF")
            text = read_resume(data, filename=filename)
            if not text or len(text) > 20000:
                raise ValueError("empty or oversized resume")
            return parse_resume(text, target_role=previous.target_role if previous else None,
                                profile_id=previous.profile_id if previous else None)
        except Exception as error:
            raise DashboardError("Resume text could not be extracted. Use an unencrypted PDF of at most 20 pages, "
                                 "or UTF-8 TXT/Markdown within 20,000 characters.") from error

    def recommend(self, profile_id: str, *, k=10, weeks=6, use_llm=False, request=None) -> WorkflowResult:
        try:
            validate_options(k=k, weeks=weeks)
            if type(use_llm) is not bool:
                raise ValueError("provider option must be boolean")
            if use_llm not in self._runners:
                self._runners[use_llm] = self._runner_factory(
                    memory=self._memory(), explainer=Explainer.from_env() if use_llm else Explainer())
            runner = self._runners[use_llm]
            result = (runner.handle_request(request, profile_id=profile_id, k=k, weeks=weeks)
                      if request is not None else runner.run(profile_id=profile_id, k=k, weeks=weeks))
            if not isinstance(result, WorkflowResult):
                raise ValueError("invalid workflow result")
            return result
        except Exception as error:
            raise DashboardError("Recommendations could not be generated. Check the data/model setup and try again.") from error

    def set_feedback(self, profile_id: str, job_id: str, value: int | None) -> None:
        try:
            if value is None:
                self._memory().clear_job_feedback(profile_id, job_id)
            else:
                self._memory().set_job_feedback(profile_id, job_id, value)
        except Exception as error:
            raise DashboardError("Feedback could not be saved. Check local storage access and try again.") from error

    def conversations(self):
        """Reuse this dashboard's MemoryStore for persistent conversation services."""
        try:
            if self._conversations is None:
                from skillpath.ui.chat_service import ChatService
                self._conversations = ChatService(self._memory())
            return self._conversations
        except Exception as error:
            raise DashboardError("Persistent chat could not be initialized. Check local storage access.") from error
