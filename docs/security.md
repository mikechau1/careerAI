# Security and privacy: M3 section for the final report

This section describes the implemented M3 controls and their limits. It is
material for incorporation into the final report, not a claim that the final
report or a comprehensive security assessment is complete.

## Local data, retention, and deletion

Raw PDF/TXT/Markdown uploads are parsed in process and are not archived to disk.
Saving a profile stores entered or extracted resume text in local SQLite at
`data/skillpath.db`. Profile IDs scope sessions, messages, and job feedback; local
profile selection is not authentication or authorization between OS users.

The dashboard's **Delete local profile** control requires explicit selection.
`MemoryStore.delete_profile(profile_id)` transactionally removes that profile,
its sessions, all chat messages in those sessions, and its job feedback. Other
profiles are preserved. On success the current browser's profile editor, upload
widget, recommendation results, and conversation selection are cleared. A failed
delete rolls back the complete operation. Other open browser tabs can retain
previously displayed information until cleared/reloaded. Old chat/session/feedback
access is rejected after deletion. Explicitly saving a profile copy retained
elsewhere can store that information again.

This is logical deletion, not physical erasure of SQLite free pages, OS backups,
browser copies, or storage-device history. New SQLite files use owner-only file
permissions; existing file permissions are not changed automatically.

## Agent capabilities and explicit execution

Profile, Job Market, and Learning are LangChain tools invoked by the existing
LangGraph workflow. Each receives only its own callable registry, including the
minimum memory getter it needs. This limits exposed APIs; Python code is not
sandboxed. Recommendation algorithms and the skill taxonomy are unchanged.

The separate **Run a career request** control explicitly invokes the existing
pipeline through `CareerOrchestrator.handle_request`. It uses a saved profile and
validated settings/role names. A target role in a request affects that run only;
it does not edit saved data. Historical chat remains explanation-only and refuses
execution/edit requests. Profile/settings/feedback/result changes invalidate old
conversation context. Tool outputs and retrieved documents are untrusted data.

## Optional LLM boundary

Basic execution uses deterministic explanations and needs no paid credentials.
Opting into OpenAI/Azure sends only approved claim labels and opaque selection
handles. Raw resumes, chat history, questions, source descriptions, URLs, and
original source IDs are excluded from that context. Email/contact patterns are
redacted in claim labels and again recursively at the final outbound message
boundary, including Unicode email tokens, dotted/international phones, common
extensions, normalized Unicode digits, and format-character obfuscation.

Contact redaction is conservative pattern matching, not a complete PII detector
for names, postal addresses, vanity numbers, images, or arbitrary encodings. Raw
resume exclusion is the primary privacy boundary. Local grounded evidence may
retain its original source text; provider sanitization does not rewrite local
records. Provider failures or unsupported responses fall back to deterministic
claims. Provider output cannot introduce arbitrary prose, sources, or URLs.
Configured calls have bounded output, a timeout, and no automatic retries.

## Persistent execution metadata

Each workflow run has a fresh random run ID. Agent transitions and tool-call
start/completion/failure/skipped events are appended to local
`logs/agent-tools.jsonl`, including UTC timestamp, agent, tool, and status. Set
`SKILLPATH_AUDIT_DIR` to redirect runtime logs to an isolated directory. Events
are written during execution, so an interrupted call can leave a start event
without a completion event. File writes use append mode; a crash/storage failure
can leave an incomplete final line. Readers should treat such a line as incomplete.

The writer accepts only fixed agent/tool/status values. It does not record
profile IDs, prompts, filenames, arguments, results, exception text, resume
content, or chat messages. These anonymous metadata records are retained when
a profile is deleted. New log files request owner-only POSIX permissions; existing file
permissions are preserved. The log directory is git-ignored. Logging failures
produce a sanitized warning and partial workflow status while preserving useful
results; a subsequent run retries logging. Disk capacity and log retention remain
the local operator's responsibility.

The orchestrator disables external LangSmith tracing for its invocation scope.
Custom tool/provider calls outside that runner remain the host application's
responsibility. Trusted local preparation is required for pickle/joblib artifacts.

## Input and rendering safeguards

Existing input bounds cover profiles, skills, uploads, workflow sizes, feedback,
and chat. PDF type/signature/page/encryption checks are preflight checks, not a
parser sandbox or hard CPU limit. Shared acyclic data is accepted; cyclic/deep/
oversized payloads are rejected. Instruction-pattern checks are defense in depth.
Evidence references must belong to the explained item, and rendered external
links must be supplied HTTP(S) URLs. Untrusted content is displayed as text.
Streamlit hides internal exception details.

## Verification evidence and remaining integration limits

Tests cover scoped specialist registries, exact NL commands, saved-profile
isolation, atomic deletion and rollback, browser-state reset, fake-client outbound
messages, persistent sanitized logs, logging failure/recovery, and unchanged
read-only chat behavior. They also retain existing M3 guardrail regressions.

Fake provider clients establish the contents passed to the SDK; they do not
establish a live provider integration. Synthetic fixture runs establish interface
compatibility, not real recommendation quality. Dataset-dependent and unavailable
semantic-dependency tests must be reported separately from executed tests. Browser
smoke runners using lexical substitutes do not verify sentence-transformer or
Chroma retrieval.
