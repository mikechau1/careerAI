# SkillPath AI
n[![CI](https://github.com/mikechau1/careerAI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikechau1/careerAI/actions/workflows/ci.yml)

**An agentic hybrid recommender for personalized career development. CMPE 256 (Recommender Systems) project.**

SkillPath AI reads a user's resume and career goal, then recommends:

- **Jobs** that match the user's skills
- **Skill gaps** for a target role
- **Courses** that cover those gaps
- **A learning roadmap**, explained in plain language by an AI assistant

The recommendation algorithms do the ranking. The AI agents coordinate them and explain the results. They do not replace them.

## Research question

> Does a hybrid, agentic recommender improve personalized career and learning recommendations compared to traditional content-based filtering?

We compare three models on the same test profiles using Precision@K, Recall@K, NDCG@K and F1:

| Model | Approach |
|---|---|
| 1. Traditional | TF-IDF + cosine similarity |
| 2. Semantic | Sentence embeddings + ChromaDB vector retrieval |
| 3. Agentic hybrid | Combined ranking + association rules + user feedback + agents |

## Architecture

```mermaid
flowchart TD
    U[Streamlit UI: resume, target role, chat] --> O[Orchestrator agent]
    O --> P[Profile agent]
    O --> J[Job market agent]
    O --> L[Learning agent]
    P & J & L --> R[Recommendation engine<br/>TF-IDF, embeddings, hybrid, skill gap, ARM]
    R --> M[(SQLite memory + feedback)]
    R --> E[Explainer agent: RAG + guardrails]
    E --> U
```

## Getting started

Requires Python 3.10+.

```bash
git clone https://github.com/mikechau1/careerAI.git
cd careerAI
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional provider settings; no API key needed for the dashboard
```

Download the datasets into `data/raw/` as described in [data/README.md](data/README.md).

**Run the app**

```bash
streamlit run src/skillpath/ui/app.py
```

The dashboard supports resume extraction (PDF/TXT/Markdown), canonical skills,
target-role selection, optional experience/degree, and experience/interests/goals
in the existing profile text field. Save a profile locally or load an existing
one, then choose **Save and recommend**. Profiles persist in SQLite; results stay
in the current browser session. Local profile selection is not authentication.

Results show jobs and ranking scores, grounded explanations with evidence IDs,
a Plotly skill-gap chart, courses with supplied links, and weekly roadmaps.
Thumbs-up/down feedback is stored by profile; rerun recommendations to apply it.
Changing profiles or saving edits clears old results. No sample recommendations
are substituted when real data is missing.

Profile editing, resume extraction, and SQLite storage work without external
datasets or API credentials. Real recommendations require annotated
`data/processed/jobs.parquet` and `courses.parquet` (see [data setup](data/README.md)).
Prepare M2 job artifacts explicitly before a classroom demonstration:

```bash
python -m skillpath.recsys.tfidf --fit
python -m skillpath.recsys.semantic --index
```

Job ranking needs a matching TF-IDF cache, Chroma jobs index, and the configured
sentence-transformer model. Initial model preparation may require a download.
The dashboard reports missing artifacts and preserves available partial results.
Its readiness checks indicate file presence, not index/model compatibility.
Explanations are deterministic by default; the optional LLM checkbox uses existing
OpenAI/Azure configuration and falls back safely. Uploaded files are not written
to disk; saved profile context/extracted text is stored in the ignored local database.

The **Career assistant** uses `st.chat_input`/`st.chat_message` and saves conversations
through the same SQLite MemoryStore. The first message starts a conversation;
use **New conversation** to reset focus, or **Open conversation** to reload history.
Ask about current jobs, gaps, courses, roadmap weeks, or the agents/tools used.
Follow-ups such as "What about the second one?" and "Show its score" use the
previous structured topic, not factual claims supplied in earlier chat messages.

Chat explains existing LangGraph outputs and reuses M3-03 evidence, including
provider-assisted claims when already present. It makes no additional provider
calls, does not run recommendations, and cannot edit profiles or job feedback.
Use the dashboard controls for those actions. No paid credentials are needed.

Conversations are bound to saved profile/settings/feedback/result fingerprints.
When that context changes, history stays readable but further replies require
a new conversation. Recommendation snapshots are not persisted: after restarting
the app, regenerate results before discussing them. Missing results produce
guidance instead of fabricated answers. New chat turns are appended atomically;
stale concurrent writers are rejected and must reload. Profile/feedback snapshots
are checked inside the write transaction. Legacy unanswered messages can still be
retried without duplicating the question. Failed new writes keep an unsaved draft
in the browser session for explicit retry, without committing a partial turn.

M3 input bounds apply at UI, agent, and storage boundaries. Profile text is limited
to 20,000 characters and skill collections to 400 names. Workflow requests allow
at most 50 jobs, 20 gaps, and 5 courses per gap. Feedback is capped at 200 jobs per
profile to bound hybrid similarity work; existing preferences can be updated or
cleared through MemoryStore. Excess legacy feedback is withheld from inference.
Uploads are limited to 5 MB; PDFs
must be unencrypted and at most 20 pages, while text uploads must be UTF-8.
Parsing stays in process; these checks are not a PDF sandbox or hard CPU limit.
Chat messages are limited to 2,000 input characters and conversations to 201 stored
messages through the chat API (normally 100 turns plus context metadata). Start a
new conversation at the limit; existing data is retained. Larger legacy histories
remain in SQLite but are not loaded into the chat UI.

The application runner disables environment-enabled external LangSmith tracing.
Optional providers receive only approved claim labels and opaque selection handles,
not raw questions, resume/profile fields, descriptions, or URLs; contact redaction
on claim labels is best effort. Custom callbacks/providers outside that runner
remain the host application's responsibility. New SQLite files use owner-only
permissions; existing file permissions are left unchanged. Local profile IDs
scope operations but do not authenticate users. Model/joblib artifacts must come
from trusted preparation; loading arbitrary pickle-based caches is not safe.
The Streamlit configuration hides internal exception details from browser users.

Use **Run a career request** to explicitly execute `recommend jobs`,
`what am I missing for Data Engineer`, or `make me a roadmap` with the saved
profile. This is separate from historical chat. **Delete local profile** removes
that profile's saved text, conversations, and feedback and clears the current
browser's editor/upload/results. Anonymous agent/tool metadata is persisted in
`logs/agent-tools.jsonl` (override with `SKILLPATH_AUDIT_DIR`).

The [M3 security and privacy section](docs/security.md) documents deletion scope,
provider-bound contact redaction, persistent logs, verification, and limitations
for later incorporation into the final report; it does not complete that report.

**MCP tools (M6-03)**

The job, skill-gap and course recommenders are also exposed as MCP tools
(`search_jobs`, `skill_gap`, `recommend_courses`):

```bash
python -m skillpath.mcp_server   # stdio MCP server; needs the same prepared M2 artifacts
```

The agents can call the recommenders through this server instead of in process:

```python
from skillpath.agents import CareerOrchestrator
from skillpath.agents.mcp_tools import McpCareerClient

with McpCareerClient() as client:   # starts the server once and keeps one session open
    result = CareerOrchestrator(tools=client.career_tools()).run(profile, k=10)
```

Results match the in-process tools record for record (NaN arrives as null, arrays as
lists). The server rejects loosely typed numbers (`"5"`, `true`) and applies the same bounds as the app, maps skill
aliases to canonical names (reporting unknown ones in `ignored_skills`) and returns only
generic messages for unexpected errors. It receives profile text, so connect it only to
trusted clients. MCP mode is opt-in: the dashboard still calls the tools in process.

**Run the tests**

```bash
pytest
```

## Project structure

```
careerAI/
├── data/               # datasets (git-ignored; see data/README.md)
│   ├── raw/            #   downloaded datasets
│   └── processed/      #   cleaned outputs, e.g. jobs.parquet
├── src/skillpath/
│   ├── config.py       # shared paths and settings; import from here
│   ├── recsys/         # TF-IDF, semantic, hybrid, skill gap, ARM, courses
│   ├── agents/         # LangGraph orchestrator and agents
│   └── ui/app.py       # Streamlit app
├── notebooks/          # exploration (EDA, ARM experiments)
├── eval/               # evaluation set and run_eval.py
├── docs/               # report, slides, diagrams
└── tests/
```

## Working on tasks

Tasks are on the [project board](https://github.com/users/mikechau1/projects/3). Each card has a step code such as `M2-03`:

- **M1** Setup and data
- **M2** Recommenders
- **M3** Agents and UI
- **M4** Evaluation
- **M5** Deliverables
- **M6** Stretch goals

Work in step order within each phase. Move the card to **In progress** when you start it.

**Workflow**

1. Create a branch named after the step, e.g. `m2-01-tfidf-baseline`.
2. Open a PR to `main` and put the step code in the PR title.
3. Check off the card's acceptance criteria before you merge.

**Rules**

- Never commit `.env`, datasets or uploaded resumes. `.gitignore` already excludes them.
- Take file paths from `skillpath.config` instead of hard-coding them.
