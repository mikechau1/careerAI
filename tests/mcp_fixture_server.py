"""A SkillPath MCP server over stdio with fixture tools, for tests/test_mcp.py.

It runs the real server code (validation, normalization, payloads) without data files.
"""

import sys
import time

import pandas as pd

from skillpath.agents.tools import CareerTools
from skillpath.mcp_server import build_server


def jobs(profile, *, k, feedback):
    if "--slow" in sys.argv:  # for lifecycle tests: a call that is still running when the client closes
        time.sleep(600)  # far longer than any test waits
    return pd.DataFrame({"job_id": ["j1", "j2"], "title": ["Data Engineer", "Analytics Engineer"],
                         "role_family": ["Data Engineer"] * 2, "company": ["A", "B"], "location": ["x", "y"],
                         "score": [0.9, 0.7]}).head(k)


def gaps(profile, *, n):
    return pd.DataFrame({"skill": ["Apache Spark", "Apache Airflow"], "category": ["Data", "Data"],
                         "share": [0.4, 0.3], "status": ["Missing", "Missing"], "boost": [0.0, 0.0],
                         "priority": [0.4, 0.3]}).head(n)


if __name__ == "__main__":
    build_server(CareerTools(jobs=jobs, gaps=gaps)).run("stdio")
