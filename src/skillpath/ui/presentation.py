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


# Status colors from the design system; each also differs in lightness so the chart doesn't
# rely on hue alone, and the status is repeated in the hover text and the table. All three keep
# >=3:1 contrast against both the light and the dark page background.
GAP_COLORS = {"Missing": "#B45309", "Improve": "#0369A1", "Matched": "#15803D"}


def gap_figure(gaps):
    frame = gap_table(gaps)
    if frame.empty:
        return None
    figure = go.Figure(go.Bar(x=frame["Priority"].tolist(), y=[html.escape(s) for s in frame["Skill"]],
                              orientation="h", marker_color=[GAP_COLORS.get(s, "#64748B") for s in frame["Status"]],
                              customdata=[html.escape(s) for s in frame["Status"]],
                              hovertemplate="%{y}<br>%{customdata} · priority %{x:.3f}<extra></extra>"))
    figure.update_layout(xaxis_title="Skill-gap priority", yaxis_title=None,
                          yaxis={"autorange": "reversed"}, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                          height=max(260, 44 + 34 * len(frame)), bargap=0.35,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          # text and grid colors come from Streamlit's chart theme, so the chart
                          # follows light and dark mode
                          font={"family": "Fira Sans, system-ui, sans-serif", "size": 13},
                          xaxis={"zeroline": False})
    return figure


def supplied_link(url, *, ui=st, label="Open supplied course/source link", **kwargs):
    """Render a link only if it is a safe http(s) URL taken from the data; never invent one."""
    checked = safe_url(url)
    if checked is not None:
        ui.link_button(label, checked, **kwargs)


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
    # A popover rather than an expander: callers render this inside a "Why this ..." expander,
    # and Streamlit does not allow expanders to nest.
    with ui.popover("Evidence references", icon=":material/source:"):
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
    notes = list(dict.fromkeys(result.warnings))
    if notes:
        # Caveats about the results: kept available but collapsed, so they don't push the results down
        with ui.expander(f"Notes on these results ({len(notes)})", icon=":material/info:"):
            for warning in notes:
                ui.warning(markdown_text(warning))
    if result.explanations is not None and result.explanations.reason:
        ui.info(markdown_text(result.explanations.reason))
    for column, name, count in zip(ui.columns(3), ("Jobs", "Skill gaps", "Courses"),
                                   (len(result.jobs), len(result.gaps), len(result.courses))):
        column.metric(name, count, border=True)
    with ui.container(key="results"):  # key -> CSS class st-key-results (quiet underline tabs)
        jobs_tab, gaps_tab, courses_tab, roadmap_tab = ui.tabs(["Jobs", "Skill gaps", "Courses", "Learning roadmap"])
    with jobs_tab:
        ui.subheader("Recommended jobs")
        ui.caption("Ranking scores are model scores, not probabilities. Postings come from a January 2024 "
                   "LinkedIn dataset, so many links will have expired.")
        if not result.jobs:
            ui.info("No job recommendations were returned.")
        scores = [s for s in (finite_number(j.get("score")) for j in result.jobs) if s is not None]
        top = max(scores) if scores and max(scores) > 0 else None
        for index, job in enumerate(result.jobs, 1):
            with ui.container(border=True, key=f"card-job-{index}"):  # key -> CSS class st-key-card-*
                cols = ui.columns([4, 1.5], vertical_alignment="center")
                with cols[0]:
                    ui.text(f"{index}. {label(job.get('title'))}")
                    ui.text(f"Company: {label(job.get('company'))} | Location: {label(job.get('location'))}")
                    supplied_link(job.get("url"), ui=ui, label="View original posting",
                                  icon=":material/open_in_new:", type="tertiary")
                score = finite_number(job.get("score"))
                with cols[1]:
                    ui.text(f"Ranking score: {score:.3f}" if score is not None else "Ranking score unavailable")
                    if score is not None and top:
                        ui.progress(min(max(score / top, 0.0), 1.0), text="Relative to top match")
                job_id = job.get("job_id")
                with ui.expander("Why this job", icon=":material/fact_check:"):
                    render_explanation(result.explanations, "job", job_id, ui=ui)
                if on_feedback is not None and result.profile and result.profile.profile_id and isinstance(job_id, str):
                    current = result.feedback.get(job_id)
                    feedback_cols = ui.columns([1.6, 1, 1, 1], vertical_alignment="center")
                    with feedback_cols[0]:
                        ui.text("Your feedback: " + ({1: "thumbs up", -1: "thumbs down"}.get(current, "none")))
                    buttons = (("Thumbs up", 1, ":material/thumb_up:"), ("Thumbs down", -1, ":material/thumb_down:"),
                               ("Clear feedback", None, ":material/close:"))
                    for column, (name, value, icon) in zip(feedback_cols[1:], buttons):
                        if column.button(name, key=f"feedback:{result.profile.profile_id}:{job_id}:{value}",
                                         icon=icon, type="tertiary"):
                            on_feedback(result.profile.profile_id, job_id, value)
    with gaps_tab:
        ui.subheader("Prioritized skill gaps")
        ui.caption("Priority = how often the target role's postings ask for the skill, boosted when it "
                   "naturally follows skills you already have.")
        figure = gap_figure(result.gaps)
        if figure is None:
            ui.info("No plottable skill gaps were returned.")
        else:
            chart_col, table_col = ui.columns([3, 2])
            with chart_col:
                ui.plotly_chart(figure, config={"displayModeBar": False})
            with table_col:
                ui.dataframe(gap_table(result.gaps), hide_index=True,
                             column_config={"Priority": ui.column_config.NumberColumn("Priority", format="%.3f")})
    with courses_tab:
        ui.subheader("Recommended courses")
        if not result.courses:
            ui.info("No course recommendations were returned. Uncovered skills remain in the roadmap where available.")
        grid = ui.columns(2)
        for position, course in enumerate(result.courses):
            with grid[position % 2], ui.container(border=True, key=f"card-course-{position}"):
                ui.text(label(course.get("title")))
                ui.text(f"Provider: {label(course.get('provider'))} | Difficulty: {label(course.get('difficulty'))}")
                ui.text(f"Recommended gap: {label(course.get('gap_skill'))}")
                supplied_link(course.get("url"), ui=ui)
                with ui.expander("Why this course", icon=":material/fact_check:"):
                    render_explanation(result.explanations, "course", course.get("course_id"), ui=ui)
    with roadmap_tab:
        ui.subheader("Weekly learning roadmap")
        if result.roadmap is None or not result.roadmap.weeks:
            ui.info("No weekly roadmap was returned. Review clarifications, gaps, or pipeline messages.")
        else:
            references = {c.course_id: c for c in result.roadmap.courses}
            for week in result.roadmap.weeks:
                with ui.expander(f"Week {week.number}", expanded=week.number <= 2, icon=":material/calendar_month:"):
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
    with ui.expander("How these results were produced", icon=":material/account_tree:"):
        ui.dataframe([{"Agent": e.agent, "Tool": e.tool or "", "Status": e.status} for e in result.trace],
                      hide_index=True)
