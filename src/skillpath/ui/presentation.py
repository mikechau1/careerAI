"""Safe presentation helpers: plain text for untrusted content, supplied links only."""

import html
import math
from numbers import Real
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from skillpath.agents.guardrails import claim_sources, safe_url


def markdown_text(value) -> str:
    """Escape Markdown as well as HTML for Streamlit status/label elements."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", html.escape(str(value), quote=True))


def finite_number(value) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool) and -1e9 <= value <= 1e9 and math.isfinite(value):
        return float(value)
    return None


def label(value, default="Not supplied") -> str:
    return value if isinstance(value, str) and value.strip() else default


def gap_table(gaps) -> pd.DataFrame:
    rows = []
    for row in gaps:
        priority = finite_number(row.get("priority"))
        if isinstance(row.get("skill"), str) and priority is not None and priority >= 0:
            rows.append({"Skill": row["skill"], "Status": label(row.get("status")), "Priority": priority})
    return pd.DataFrame(rows, columns=["Skill", "Status", "Priority"])


def gap_figure(gaps):
    frame = gap_table(gaps)
    if frame.empty:
        return None
    colors = {"Missing": "#d97706", "Improve": "#2563eb", "Matched": "#16a34a"}
    figure = go.Figure(go.Bar(x=frame["Priority"].tolist(), y=[html.escape(s) for s in frame["Skill"]],
                              orientation="h", marker_color=[colors.get(s, "#64748b") for s in frame["Status"]],
                              hovertemplate="%{y}<br>Priority: %{x:.3f}<extra></extra>"))
    figure.update_layout(xaxis_title="Skill-gap priority", yaxis_title=None,
                          yaxis={"autorange": "reversed"}, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return figure


def supplied_link(url, *, ui=st):
    checked = safe_url(url)
    if checked is not None:
        ui.link_button("Open supplied course/source link", checked)


def render_explanation(bundle, kind, item_id, *, ui=st):
    item = next((i for i in bundle.items if i.kind == kind and i.item_id == item_id), None) if bundle else None
    if item is None:
        ui.text("A grounded explanation is unavailable for this recommendation.")
        return
    evidence = {e.evidence_id: e for e in bundle.evidence}
    referenced = []
    ui.text("Grounded explanation")
    for claim in item.claims:
        if not claim_sources(claim, kind, item_id, bundle.evidence):
            ui.warning("A claim was omitted because its evidence reference is unavailable.")
            continue
        ui.text(claim.text)
        ui.text("Evidence: " + ", ".join(claim.evidence_ids))
        referenced.extend(claim.evidence_ids)
    for caveat in item.caveats:
        ui.text(caveat)
    with ui.expander("Evidence references"):
        for evidence_id in dict.fromkeys(referenced):
            source = evidence[evidence_id]
            ui.text(f"{source.evidence_id}\nSource: {source.source}")
            for field, value in source.fields.items():
                if value is None:
                    continue
                if field == "url":
                    supplied_link(value, ui=ui)
                else:
                    ui.text(f"{field}: {', '.join(map(str, value)) if isinstance(value, (list, tuple)) else value}")


def render_results(result, *, on_feedback=None, ui=st):
    if result.status == "clarification_required":
        for question in result.clarifications:
            ui.info(markdown_text(question))
        return
    if result.status == "failed":
        ui.error("Recommendations are unavailable. Check data readiness and the reported tool errors.")
    elif result.status == "partial":
        ui.warning("Some pipeline steps could not finish. Available results are shown below.")
    else:
        ui.success("Recommendation workflow completed.")
    for issue in result.issues:
        ui.error(markdown_text(f"{issue.agent} / {issue.tool}: {issue.message}"))
    for warning in dict.fromkeys(result.warnings):
        ui.warning(markdown_text(warning))
    if result.explanations is not None and result.explanations.reason:
        ui.info(markdown_text(result.explanations.reason))
    for column, name, count in zip(ui.columns(3), ("Jobs", "Skill gaps", "Courses"),
                                   (len(result.jobs), len(result.gaps), len(result.courses))):
        column.metric(name, count)
    jobs_tab, gaps_tab, courses_tab, roadmap_tab = ui.tabs(["Jobs", "Skill gaps", "Courses", "Learning roadmap"])
    with jobs_tab:
        ui.subheader("Recommended jobs")
        ui.caption("Ranking scores are model scores, not probabilities. Dataset postings may no longer be open.")
        if not result.jobs:
            ui.info("No job recommendations were returned.")
        for index, job in enumerate(result.jobs, 1):
            with ui.container(border=True):
                ui.text(f"{index}. {label(job.get('title'))}")
                ui.text(f"Company: {label(job.get('company'))} | Location: {label(job.get('location'))}")
                score = finite_number(job.get("score"))
                ui.text(f"Ranking score: {score:.3f}" if score is not None else "Ranking score unavailable")
                job_id = job.get("job_id")
                render_explanation(result.explanations, "job", job_id, ui=ui)
                if on_feedback is not None and result.profile and result.profile.profile_id and isinstance(job_id, str):
                    current = result.feedback.get(job_id)
                    ui.text("Your feedback: " + ({1: "thumbs up", -1: "thumbs down"}.get(current, "none")))
                    for column, name, value in zip(ui.columns(3), ("Thumbs up", "Thumbs down", "Clear feedback"), (1, -1, None)):
                        if column.button(name, key=f"feedback:{result.profile.profile_id}:{job_id}:{value}"):
                            on_feedback(result.profile.profile_id, job_id, value)
    with gaps_tab:
        ui.subheader("Prioritized skill gaps")
        figure = gap_figure(result.gaps)
        if figure is None:
            ui.info("No plottable skill gaps were returned.")
        else:
            ui.plotly_chart(figure)
            ui.dataframe(gap_table(result.gaps), hide_index=True)
    with courses_tab:
        ui.subheader("Recommended courses")
        if not result.courses:
            ui.info("No course recommendations were returned. Uncovered skills remain in the roadmap where available.")
        for course in result.courses:
            with ui.container(border=True):
                ui.text(label(course.get("title")))
                ui.text(f"Provider: {label(course.get('provider'))} | Difficulty: {label(course.get('difficulty'))}")
                ui.text(f"Recommended gap: {label(course.get('gap_skill'))}")
                supplied_link(course.get("url"), ui=ui)
                render_explanation(result.explanations, "course", course.get("course_id"), ui=ui)
    with roadmap_tab:
        ui.subheader("Weekly learning roadmap")
        if result.roadmap is None or not result.roadmap.weeks:
            ui.info("No weekly roadmap was returned. Review clarifications, gaps, or pipeline messages.")
        else:
            references = {c.course_id: c for c in result.roadmap.courses}
            for week in result.roadmap.weeks:
                with ui.expander(f"Week {week.number}", expanded=True):
                    ui.text("Phase: " + week.phase)
                    for objective in week.objectives:
                        ui.text("Objective: " + objective)
                    for topic in week.topics:
                        ui.text(f"Topic: {topic.skill} ({topic.status})")
                        if topic.prerequisites:
                            ui.text(f"Dependencies ({topic.prerequisite_basis}): " + ", ".join(topic.prerequisites))
                        for note in topic.notes:
                            ui.text(note)
                        for course_id in topic.course_ids:
                            course = references.get(course_id)
                            if course is not None:
                                ui.text("Resource: " + course.title)
                                supplied_link(course.url, ui=ui)
                            else:
                                ui.text("A referenced course is unavailable.")
    with ui.expander("How these results were produced"):
        ui.dataframe([{"Agent": e.agent, "Tool": e.tool or "", "Status": e.status} for e in result.trace],
                      hide_index=True)
