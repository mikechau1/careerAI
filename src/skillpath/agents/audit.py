"""Local JSONL execution metadata. Never accept arguments, results, or free text."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


_AGENTS = {"profile", "job_market", "learning", "explainer"}
_TOOLS = {None, "MemoryStore.get_profile", "MemoryStore.get_job_feedback", "parse_resume",
          "normalize_skills", "hybrid.recommend", "prioritized_gaps", "recommend_courses",
          "generate_roadmap", "explain_recommendations"}
_STATUSES = {"started", "completed", "failed", "skipped", "clarification_required"}


class ExecutionLog:
    def __init__(self):
        self.run_id = uuid4().hex

    def __call__(self, agent, tool, status):
        if agent not in _AGENTS or tool not in _TOOLS or status not in _STATUSES:
            raise ValueError("Invalid execution metadata")
        from skillpath.config import LOG_DIR
        directory = Path(os.environ.get("SKILLPATH_AUDIT_DIR", str(LOG_DIR)))
        directory.mkdir(parents=True, exist_ok=True)
        record = {"run_id": self.run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                  "agent": agent, "tool": tool, "status": status}
        encoded = (json.dumps(record) + "\n").encode("utf-8")
        descriptor = os.open(directory / "agent-tools.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            if os.write(descriptor, encoded) != len(encoded):
                raise OSError("Incomplete execution log write")
        finally:
            os.close(descriptor)
