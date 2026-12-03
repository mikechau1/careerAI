# M3-02 orchestrator API

`CareerOrchestrator.agent_tools` exposes Profile, Job Market, and Learning as
LangChain `StructuredTool` objects. LangGraph invokes their tools in that order;
later milestones append the existing Explainer node. Each specialist receives a
frozen registry containing only its own callables. These registries limit exposed
APIs; they are not a sandbox for arbitrary Python code.

The existing `CareerTools` injection API and `run()` API remain available.
Prepared models can still be supplied using `CareerTools(jobs=model.recommend)`.

```python
runner = CareerOrchestrator(tools=tools, memory=store)
result = runner.handle_request("recommend jobs", profile_id=saved.profile_id)
result = runner.handle_request("what am I missing for Data Engineer", profile_id=saved.profile_id)
result = runner.handle_request("make me a roadmap", profile_id=saved.profile_id, weeks=4)
```

These commands explicitly execute the existing workflow; they do not synthesize
recommendations or silently save profile edits. A role named in a command must
match a supported role family and affects only that run. The caller must supply
an explicit profile or saved profile ID. Conflicting explicit roles are rejected.
Unknown commands are rejected before tool execution. Incomplete profiles return
the existing structured clarifications. Every command preserves the full workflow
so existing callers receive compatible results, including jobs, gaps, courses,
and roadmaps when available. Historical chat remains a separate, read-only
explanation API; calling `answer_question` is not equivalent to `handle_request`.
