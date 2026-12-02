"""M6-03: let the agents call the recommenders through the SkillPath MCP server.

    from skillpath.agents import CareerOrchestrator
    from skillpath.agents.mcp_tools import McpCareerClient

    with McpCareerClient() as client:              # starts `python -m skillpath.mcp_server`
        result = CareerOrchestrator(tools=client.career_tools()).run(profile, k=10)

career_tools() returns the usual CareerTools with jobs, gaps and courses routed through
MCP (search_jobs, skill_gap, recommend_courses). Resume parsing, taxonomy lookups and
the roadmap stay in process: they are local helpers, not recommenders. The agents and
their trace are unchanged, so tool failures still surface as WorkflowIssues.

The orchestrator is synchronous and the MCP client is async, so the client keeps one MCP
session open on a background event loop, and the server process is started once per
client, not once per call. (What each call loads is up to the tools: the default
search_jobs reloads the TF-IDF cache and Chroma vectors per call, exactly as in process.)
The default server runs with this process's environment (from the repository root), so
EMBEDDING_MODEL and the Hugging Face cache settings match direct mode.

Pass server= to connect elsewhere: an MCPServer instance (in-process, for tests),
StdioServerParameters, or a URL. A client connects once: if the server dies or the client
is closed, later calls fail with McpToolError; create a new client to reconnect. Always close() the client (or use `with`), or its
server process lives until this process exits.
"""

import asyncio
import os
import sys
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace

import pandas as pd
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from skillpath.agents.tools import CareerTools
from skillpath.config import ROOT_DIR
from skillpath.mcp_server import UNAVAILABLE

START_TIMEOUT = 60.0
CALL_TIMEOUT = 300.0   # a cold search_jobs call loads the TF-IDF cache, Chroma vectors and the embedding model
CLOSE_TIMEOUT = 10.0


class McpToolError(RuntimeError):
    """An MCP tool call failed; the message is the server's (already sanitized) text."""


def default_server() -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", "skillpath.mcp_server"], cwd=str(ROOT_DIR),
                                 env=dict(os.environ))


class McpCareerClient:
    """A synchronous MCP client for the SkillPath tools. Use as a context manager, or call close()."""

    def __init__(self, server=None, *, call_timeout: float = CALL_TIMEOUT, start_timeout: float = START_TIMEOUT):
        self._server = server if server is not None else default_server()
        self._call_timeout, self._start_timeout = call_timeout, start_timeout
        self._loop = self._client = self._task = self._thread = None
        self._closing = False
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._error: BaseException | None = None

    # --- lifecycle -------------------------------------------------------------------
    def __enter__(self) -> "McpCareerClient":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        with self._lock:  # atomic, so two concurrent start() calls cannot launch two sessions
            if self._thread is not None or self._closing:
                raise McpToolError("a client can only be started once; create a new client")
            self._thread = threading.Thread(target=self._thread_main, name="skillpath-mcp-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(self._start_timeout):
            self.close()
            raise McpToolError("MCP server did not start in time")
        if self._error is not None or self._client is None:
            self.close()
            raise McpToolError("could not connect to the MCP server") from self._error

    def close(self) -> None:
        """Cancel the session (also a pending startup handshake), which stops the server process.

        Safe to call more than once and from several threads: only the first call cancels,
        because a second cancel would interrupt the SDK's own shutdown of the server process."""
        with self._lock:
            first, self._closing = not self._closing, True
            loop, task = self._loop, self._task
            self._client = None
        if first and loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # loop already closed: the session has ended
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(CLOSE_TIMEOUT)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._main())
        except BaseException as error:  # surfaced to start()
            self._error = error
        finally:
            self._ready.set()

    async def _main(self) -> None:
        task = asyncio.current_task()
        with self._lock:
            self._loop, self._task = asyncio.get_running_loop(), task
            if self._closing:  # close() ran before the loop existed
                return
        try:
            async with Client(self._server, read_timeout_seconds=self._call_timeout) as client:
                with self._lock:
                    if not self._closing:
                        self._client = client
                self._ready.set()
                await asyncio.Event().wait()  # until close() cancels this task
        except asyncio.CancelledError:
            pass

    # --- calls -----------------------------------------------------------------------
    def _submit(self, coroutine_factory, what: str):
        with self._lock:  # one consistent snapshot; close() may clear these at any moment
            client, loop, thread = self._client, self._loop, self._thread
        if client is None or loop is None or not loop.is_running():
            raise McpToolError("MCP client is not connected")
        coroutine = coroutine_factory(client)
        try:
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError as error:  # the loop closed after the check above
            coroutine.close()
            raise McpToolError("MCP client is not connected") from error
        deadline = time.monotonic() + self._call_timeout + 5
        while True:
            try:
                return future.result(min(1.0, max(0.0, deadline - time.monotonic())))
            except FutureTimeout as error:
                # Stop waiting if the session thread is gone (a call queued as the loop shut
                # down is never run) or the deadline passed.
                if time.monotonic() >= deadline or not thread.is_alive():
                    future.cancel()
                    raise McpToolError(f"{what} timed out" if thread.is_alive() else "MCP client is not connected") \
                        from error
            except Exception as error:
                raise McpToolError(f"{what} failed") from error

    def tool_names(self) -> list[str]:
        listing = self._submit(lambda client: client.list_tools(), "MCP tool listing")
        return sorted(tool.name for tool in listing.tools)

    def call(self, name: str, arguments: dict) -> pd.DataFrame:
        """Call one tool and rebuild its DataFrame. Errors raise FileNotFoundError when the
        server reports missing data/artifacts (the agents report those as "unavailable"),
        otherwise McpToolError."""
        payload = self._call_raw(name, arguments)
        return pd.DataFrame(payload["records"], columns=payload["columns"])

    def _call_raw(self, name: str, arguments: dict) -> dict:
        result = self._submit(lambda client: client.call_tool(name, arguments), f"MCP tool {name}")
        if result.is_error:
            message = " ".join(getattr(block, "text", "") for block in result.content).strip()
            if message.startswith(f"Error executing tool {name}: {UNAVAILABLE}:"):
                raise FileNotFoundError(message)
            raise McpToolError(message or f"MCP tool {name} failed")
        payload = result.structured_content
        if not isinstance(payload, dict) or not isinstance(payload.get("columns"), list) \
                or not isinstance(payload.get("records"), list):
            raise McpToolError(f"MCP tool {name} returned an unexpected payload")
        return payload

    def career_tools(self, base: CareerTools | None = None) -> CareerTools:
        """CareerTools whose jobs, gaps and courses are MCP calls; the rest come from `base`."""
        def jobs(profile, *, k, feedback):
            return self.call("search_jobs", {"skills": list(profile.skills), "target_role": profile.target_role,
                                             "text": profile.text, "title": profile.title, "k": k,
                                             "feedback": dict(feedback or {})})

        def gaps(profile, *, n):
            return self.call("skill_gap", {"skills": list(profile.skills), "target_role": profile.target_role,
                                           "n": n, "skill_levels": dict(profile.skill_levels)})

        def courses(gap_frame, *, per_skill):
            records = [{"skill": s, "status": st} for s, st in zip(gap_frame["skill"], gap_frame["status"])]
            return self.call("recommend_courses", {"gaps": records, "per_skill": per_skill})

        return replace(base if base is not None else CareerTools(), jobs=jobs, gaps=gaps, courses=courses)
