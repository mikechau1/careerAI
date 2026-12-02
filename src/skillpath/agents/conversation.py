"""Deterministic follow-ups over an existing LangGraph WorkflowResult.

No recommendation runs, provider calls, or writes occur here. Optional provider-
assisted claims are reused only from M3-03's validated explanation bundle. Chat
never treats prior user/assistant prose as factual evidence or executable intent.
"""

from dataclasses import dataclass
import math
from numbers import Real
import re

from skillpath.agents.guardrails import check_request, safe_url, suspicious_text, unsafe_payload
from skillpath.agents.state import WorkflowResult


@dataclass(frozen=True)
class ChatFocus:
    topic: str
    item_id: str | None = None


@dataclass(frozen=True)
class ChatCitation:
    evidence_id: str
    source: str


@dataclass(frozen=True)
class ChatLink:
    label: str
    url: str


@dataclass(frozen=True)
class ChatReply:
    text: str
    focus: ChatFocus | None = None
    citations: tuple[ChatCitation, ...] = ()
    links: tuple[ChatLink, ...] = ()


_ACTIONS = re.compile(r"^\s*(?:(?:please|can you|could you)\s+)?(?:save|update|change|delete|remove|"
                      r"like|dislike|apply|email|send|run|rerun|refresh|recompute|generate|find|recommend|search)\b", re.I)
_FOLLOWUP = re.compile(
    r"^(?:and\s+)?(?:why|why (?:this|that) one|tell me more(?: about (?:it|that|this one))?"
    r"|what about (?:the )?(?:first|second|third|fourth|fifth|last|\d+)(?: one)?"
    r"|(?:show|what is|what are) (?:its|their|the) (?:scores?|links?|evidence|prerequisites?)"
    r"|why is (?:its|the) score(?: \d+(?:\.\d+)?)?"
    r"|what next|where should i start|what should i learn(?: first|next)?)\s*[?.!]*$", re.I)
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth|last)\b", re.I)
_BOUNDARY = "This explains existing results; no recommendation run or profile/feedback edit was executed."


def _number(value):
    return float(value) if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) else None


def _mentions(question, text):
    return isinstance(text, str) and bool(text) and bool(re.search(r"(?<!\w)" + re.escape(text) + r"(?!\w)", question, re.I))


def _select(rows, question, focus, topic, id_key, label_key):
    """Select only existing IDs/positions; ambiguous references request clarification."""
    for key in (id_key, label_key):
        matched = [r for r in rows if _mentions(question, r.get(key))]
        if matched:
            return matched
    ordinal = _ORDINAL.search(question)
    numeric = re.search(r"\b(?:week|job|course|gap)\s+(\d+)\b|\b(\d+)(?:st|nd|rd|th)\b"
                        r"|\b(?:the|about)\s+(\d+)(?: one)?[?.!]*$", question, re.I)
    if ordinal or numeric:
        value = ordinal.group(1).lower() if ordinal else next(v for v in numeric.groups() if v is not None)
        index = len(rows) if value == "last" else (_ORDINALS[value] if value in _ORDINALS else int(value))
        return rows[index - 1:index] if 1 <= index <= len(rows) else []
    referential = _FOLLOWUP.fullmatch(question.strip()) or re.search(r"\b(?:its|their|it|that|this one)\b", question, re.I)
    if referential and focus and focus.topic == topic and focus.item_id:
        return [r for r in rows if str(r.get(id_key)) == focus.item_id]
    return rows[:3]


def _explanation(result, kind, item_id):
    lines, citations, links = [], [], []
    bundle = result.explanations
    if bundle is None or bundle.status != "completed":
        return ["A grounded explanation is unavailable for this item."], citations, links
    evidence = {e.evidence_id: e for e in bundle.evidence if not unsafe_payload(e.fields)}
    item = next((item for item in bundle.items if item.kind == kind and item.item_id == item_id), None)
    if item is not None:
        for claim in item.claims:
            if (claim.evidence_ids and set(claim.evidence_ids) <= evidence.keys()
                    and not unsafe_payload(claim.text)):
                lines.append(claim.text)
                for key in claim.evidence_ids:
                    source = evidence[key]
                    citations.append(ChatCitation(key, source.source))
                    url = safe_url(source.fields.get("url"))
                    if url:
                        links.append(ChatLink("Supplied source link", url))
        lines.extend(c for c in item.caveats if not unsafe_payload(c))
    if not lines:
        lines.append("No supported explanation claims are available for this item.")
    return lines, citations, links


def answer_question(question: str, result: WorkflowResult | None, *, focus: ChatFocus | None = None) -> ChatReply:
    """Answer supported career questions from current outputs, without side effects.

    Examples: 'Explain jobs', 'What about the second one?', 'Show its score',
    'Which skill gaps matter?', 'Courses for SQL', 'Explain week 2', 'Which tools?'.
    Contextual references use only the previous structured focus, never prior prose.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        return ChatReply("Ask a career question using 1–2,000 characters.")
    if suspicious_text(question):
        return ChatReply("Instruction overrides and requests for secrets cannot be followed. Ask about the available career results.")
    if _ACTIONS.search(question):
        return ChatReply("Chat explains existing results. Use Save and recommend to run recommendations, the profile form to edit data, "
                         "or the job feedback buttons to record feedback. No requested action was executed.")
    special = bool(re.fullmatch(r"(?:which|what) (?:agents?|tools?)(?: were used| produced (?:these|the) results)?[?.!]*", question.strip(), re.I))
    week_question = bool(re.fullmatch(r"(?:explain|show|what about) (?:roadmap )?week \d+[?.!]*", question.strip(), re.I))
    reason = check_request(question)
    if reason and not special and not week_question:
        if _FOLLOWUP.fullmatch(question.strip()):
            if focus is None:
                return ChatReply("Which job, course, skill gap, or roadmap week do you mean? Ask about a category first.")
        else:
            return ChatReply(reason)
    if result is None:
        return ChatReply("No current recommendations are available in this browser session. Complete the saved profile and choose "
                         "Save and recommend on the dashboard. This chat message does not run the pipeline.")
    if result.status == "clarification_required":
        questions = [q for q in result.clarifications if not unsafe_payload(q)]
        return ChatReply("The existing workflow needs clarification: " + " ".join(questions))

    lowered = question.lower()
    if special or re.search(r"\b(?:agents?|tools?)\b", lowered):
        agents = list(dict.fromkeys(e.agent for e in result.trace if e.tool is None and e.status == "started"))
        tools = list(dict.fromkeys(e.tool for e in result.trace if e.tool and e.status == "completed"))
        return ChatReply("The current results record agents: " + (", ".join(agents) or "none") +
                         ". Completed tools: " + (", ".join(tools) or "none") +
                         ". This chat turn did not rerun those agents or tools.", ChatFocus("tools"))
    if re.search(r"\b(?:roadmaps?|weeks?|plans?)\b", lowered):
        topic = "roadmap"
    elif re.search(r"\b(?:courses?|training)\b", lowered):
        topic = "courses"
    elif re.search(r"\b(?:gaps?|skills?|missing|improve|learn|learning)\b", lowered):
        topic = "gaps"
    elif re.search(r"\b(?:jobs?|roles?)\b", lowered):
        topic = "jobs"
    elif focus:
        topic = focus.topic
    else:
        return ChatReply("Ask about jobs, skill gaps, courses, roadmap weeks, or the agents/tools used.")

    prefix = "Some pipeline steps failed; this answer uses only available results.\n" if result.status in {"partial", "failed"} else ""
    lines, citations, links = [], [], []
    selected_id = None
    if topic in {"jobs", "courses", "gaps"}:
        rows = {"jobs": result.jobs, "courses": result.courses, "gaps": result.gaps}[topic]
        id_key = {"jobs": "job_id", "courses": "course_id", "gaps": "skill"}[topic]
        if topic == "courses" and focus and focus.topic == "gaps" and focus.item_id and re.search(r"\b(?:that|this|it)\b", lowered):
            rows = [r for r in rows if r.get("gap_skill") == focus.item_id or
                    (isinstance(r.get("matched_skills"), (list, tuple)) and focus.item_id in r["matched_skills"])]
        # Quarantine after positional selection so filtering cannot relabel the
        # original second recommendation as the first recommendation.
        chosen = [row for row in _select(rows, question, focus, topic, id_key, "skill" if topic == "gaps" else "title")
                  if not unsafe_payload(row)]
        if not chosen:
            return ChatReply(prefix + f"No matching {topic} are available in the current outputs. "
                             "Review the dashboard or specify an existing item. " + _BOUNDARY, ChatFocus(topic))
        selected_id = str(chosen[0][id_key]) if len(chosen) == 1 else None
        lines.append(f"From the current {topic} output ({len(chosen)} shown):")
        for row in chosen:
            item_id = str(row[id_key])
            if topic == "gaps":
                priority = _number(row.get("priority"))
                lines.append(f"{row['skill']}: {row.get('status', 'status not supplied')}" +
                             (f", priority {priority:.3f}." if priority is not None else "."))
                if result.explanations:
                    citations.extend(ChatCitation(e.evidence_id, e.source) for e in result.explanations.evidence
                                     if e.kind == "skill_gap" and e.item_id == item_id and not unsafe_payload(e.fields))
            else:
                lines.append(f"{row.get('title') or item_id} (ID: {item_id})")
                score = _number(row.get("score"))
                if score is not None:
                    lines.append(f"Current workflow ranking score: {score:.3f} (a model score, not a probability).")
                details, refs, urls = _explanation(result, "job" if topic == "jobs" else "course", item_id)
                lines.extend(details)
                citations.extend(refs)
                links.extend(urls)
                if topic == "courses":
                    url = safe_url(row.get("url"))
                    if url:
                        links.append(ChatLink(str(row.get("title") or item_id), url))
                if "prerequisite" in lowered:
                    lines.append("Official course prerequisites are not established by these outputs. Review the roadmap's labeled study dependencies.")
    elif topic == "roadmap":
        roadmap = result.roadmap
        if roadmap is None or not roadmap.weeks:
            return ChatReply(prefix + "No weekly roadmap is available in the current outputs. " + _BOUNDARY, ChatFocus(topic))
        rows = [{"week_id": str(w.number), "title": f"week {w.number}", "week": w} for w in roadmap.weeks]
        chosen = _select(rows, question, focus, topic, "week_id", "title")
        if not chosen:
            return ChatReply("That week is outside the available roadmap. Choose one of its existing week numbers.", ChatFocus(topic))
        selected_id = chosen[0]["week_id"] if len(chosen) == 1 else None
        references = {c.course_id: c for c in roadmap.courses}
        lines.append("From the current roadmap output:")
        for row in chosen:
            week = row["week"]
            lines.append(f"Week {week.number} ({week.phase})")
            lines.extend("Objective: " + value for value in week.objectives if not unsafe_payload(value))
            for entry in week.topics:
                if unsafe_payload(entry.skill):
                    continue
                lines.append(f"Topic: {entry.skill} ({entry.status})")
                if entry.prerequisites:
                    text = f"Study dependencies ({entry.prerequisite_basis}): " + ", ".join(entry.prerequisites)
                    if not unsafe_payload(text):
                        lines.append(text)
                lines.extend(note for note in entry.notes if not unsafe_payload(note))
                for key in entry.course_ids:
                    course = references.get(key)
                    if course is not None and not unsafe_payload(course.title):
                        lines.append("Resource: " + course.title)
                        url = safe_url(course.url)
                        if url:
                            links.append(ChatLink(course.title, url))
        lines.append("Roadmap study dependencies are not verified official course prerequisites.")
    else:
        return ChatReply("Ask about jobs, skill gaps, courses, or roadmap weeks.")
    lines.extend(["Scores, gap priorities, and roadmap details above come from the current workflow output.", _BOUNDARY])
    return ChatReply(prefix + "\n".join(lines), ChatFocus(topic, selected_id), tuple(dict.fromkeys(citations)),
                     tuple(dict.fromkeys(links)))
