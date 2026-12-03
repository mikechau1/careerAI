"""Static visual theme for the Streamlit app (design system: Minimalism & Swiss Style).

Only trusted, constant CSS lives here. It never contains user or dataset content, so the
"untrusted content is plain text" rule in presentation.py is unaffected. Colors mirror
.streamlit/config.toml.

Tokens
  ink        #0F172A  headings, primary text          accent     #0369A1  actions, links, focus
  slate      #334155  body text                      accent-bg  #E0F2FE  accent tint
  muted      #475569  secondary text (4.5:1 on bg)    bg         #F8FAFC  page
  border     #E2E8F0  card and divider lines          card       #FFFFFF  surfaces
"""

from pathlib import Path

import streamlit as st

FONTS_URL = ("https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&"
             "family=Fira+Sans:wght@400;500;600;700&display=swap")

CSS = """
@import url('__FONTS_URL__');

:root {
  --sp-ink: #0F172A; --sp-slate: #334155; --sp-muted: #475569; --sp-border: #E2E8F0;
  --sp-card: #FFFFFF; --sp-bg: #F8FAFC; --sp-accent: #0369A1; --sp-accent-hover: #075985;
  --sp-accent-bg: #E0F2FE; --sp-radius: 12px;
  --sp-shadow: 0 1px 2px rgba(15, 23, 42, .06), 0 1px 3px rgba(15, 23, 42, .08);
  --sp-shadow-hover: 0 4px 12px rgba(15, 23, 42, .10);
}

/* ---------- typography ---------- */
html, body, .stApp, .stMarkdown, .stText, button, input, textarea, select,
[data-testid="stWidgetLabel"], [data-testid="stMetric"] {
  font-family: 'Fira Sans', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
code, pre, .sp-mono { font-family: 'Fira Code', ui-monospace, monospace !important; }
.stApp h1 { font-weight: 700; letter-spacing: -0.02em; color: var(--sp-ink); }
.stApp h2, .stApp h3 { font-weight: 600; letter-spacing: -0.01em; color: var(--sp-ink); }
/* Streamlit renders captions at 60% opacity, which drops #475569 to ~2.9:1; full opacity gives 7.2:1 */
[data-testid="stCaptionContainer"] { color: var(--sp-muted); opacity: 1; }

/* st.text is used for all untrusted content: make it readable body copy, not monospace */
[data-testid="stText"], [data-testid="stText"] * {
  font-family: 'Fira Sans', system-ui, sans-serif !important;
  font-size: 0.95rem; line-height: 1.55; color: var(--sp-slate);
  white-space: pre-wrap; word-break: break-word;
}

/* ---------- layout ---------- */
.block-container { max-width: 1400px; padding-top: 4.5rem; padding-bottom: 4rem; }

/* cards: containers created with key="card-..." get the class st-key-card-* (stable across
   Streamlit versions, unlike the generated emotion class names) */
[class*="st-key-card-"] {
  background: var(--sp-card); border-color: var(--sp-border) !important;
  border-radius: var(--sp-radius) !important; box-shadow: var(--sp-shadow);
  transition: box-shadow .2s ease, border-color .2s ease;
}
[class*="st-key-card-job"]:hover, [class*="st-key-card-course"]:hover {
  box-shadow: var(--sp-shadow-hover); border-color: #CBD5E1 !important;
}
/* the card title: first line of the first column in a job card's top row, or the first line of
   a course card (every st.text sits in its own container, so :first-of-type would match all) */
[class*="st-key-card-job"] > [data-testid="stLayoutWrapper"]:first-child [data-testid="stColumn"]:first-child
  [data-testid="stElementContainer"]:first-child [data-testid="stText"],
[class*="st-key-card-course"] > [data-testid="stElementContainer"]:first-child [data-testid="stText"] {
  font-weight: 600; font-size: 1.02rem; color: var(--sp-ink);
}

/* step number in the header cards */
[class*="st-key-card-step"] [data-testid="stElementContainer"]:first-child [data-testid="stCaptionContainer"] {
  color: var(--sp-accent); font-family: 'Fira Code', monospace !important; font-weight: 500;
}

/* progress-aware step cards */
[class*="st-key-card-step-"][class*="-current"] {
  border-color: var(--sp-accent) !important; background: linear-gradient(180deg, var(--sp-accent-bg), var(--sp-card) 70%);
}
[class*="st-key-card-step-"][class*="-done"] [data-testid="stElementContainer"]:first-child [data-testid="stCaptionContainer"] {
  color: #15803D;
}
[class*="st-key-card-step-"][class*="-todo"] { opacity: .85; }

/* empty-state cards */
[class*="st-key-card-empty-"] { text-align: center; padding: 2.25rem 1.5rem !important; border-style: dashed !important;
  box-shadow: none; background: transparent; }
[class*="st-key-card-empty-"] h3 { font-size: 1.15rem; display: flex; gap: .5rem; justify-content: center; align-items: center; }
[class*="st-key-card-empty-"] p { color: var(--sp-muted); max-width: 46rem; margin: 0 auto; }

/* ---------- top-level tabs (Matches / Career assistant): large segmented control ---------- */
.st-key-main-tabs .stTabs [role="tablist"] {
  background: #E2E8F0; border: none; border-radius: 14px; padding: 5px; gap: 4px; width: fit-content;
  margin-bottom: 1rem;
}
.st-key-main-tabs .stTabs [data-testid="stTab"] {
  padding: .7rem 1.4rem; border-radius: 10px; font-size: 1rem; font-weight: 600; color: var(--sp-slate);
  min-height: 44px; transition: background-color .2s ease, color .2s ease, box-shadow .2s ease;
}
.st-key-main-tabs .stTabs [data-testid="stTab"][aria-selected="true"] {
  background: var(--sp-card); color: var(--sp-accent); box-shadow: var(--sp-shadow);
}
.st-key-main-tabs .stTabs .react-aria-SelectionIndicator { display: none; }
/* inner results tabs keep the quiet underline style */
.st-key-main-tabs .st-key-results .stTabs [role="tablist"] {
  background: transparent; border-radius: 0; padding: 0; gap: .25rem; width: auto;
  border-bottom: 1px solid var(--sp-border); margin-bottom: 0;
}
.st-key-main-tabs .st-key-results .stTabs [data-testid="stTab"] {
  padding: .6rem 1rem; border-radius: 0; font-size: .95rem; font-weight: 500; color: var(--sp-muted);
  min-height: auto; box-shadow: none; background: transparent;
}
.st-key-main-tabs .st-key-results .stTabs [data-testid="stTab"][aria-selected="true"] { color: var(--sp-accent);
  background: transparent; box-shadow: none; }
.st-key-main-tabs .st-key-results .stTabs .react-aria-SelectionIndicator { display: block; }

/* assistant workspace side panel */
[class*="st-key-card-assistant-"] { padding: 1rem 1.1rem !important; }

/* the profile form sits inside the profile expander: one card, not a card in a card */
[data-testid="stExpander"] [data-testid="stForm"] { border: none; box-shadow: none; padding: 0; background: transparent; }

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
  background: var(--sp-card); border: 1px solid var(--sp-border); border-radius: var(--sp-radius);
  padding: 1rem 1.25rem; box-shadow: var(--sp-shadow);
}
[data-testid="stMetricLabel"] p { color: var(--sp-muted); font-weight: 500; text-transform: uppercase;
  letter-spacing: .06em; font-size: .78rem; }
[data-testid="stMetricValue"] { color: var(--sp-ink); font-weight: 700; }

/* ---------- tabs ---------- */
.stTabs [role="tablist"] { gap: .25rem; border-bottom: 1px solid var(--sp-border); }
.stTabs [data-testid="stTab"] { padding: .6rem 1rem; font-weight: 500; color: var(--sp-muted);
  transition: color .2s ease; }
.stTabs [data-testid="stTab"][aria-selected="true"] { color: var(--sp-accent); }
.stTabs [data-testid="stTab"]:hover { color: var(--sp-ink); }

/* ---------- buttons ---------- */
.stButton button, .stFormSubmitButton button, .stLinkButton a {
  border-radius: 10px; font-weight: 500; min-height: 2.6rem; cursor: pointer;
  transition: background-color .2s ease, border-color .2s ease, box-shadow .2s ease, color .2s ease;
}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--sp-accent) !important; border-color: var(--sp-accent) !important; color: #fff !important;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--sp-accent-hover) !important; border-color: var(--sp-accent-hover) !important;
}
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible, input:focus-visible,
textarea:focus-visible, [data-baseweb="select"]:focus-within {
  outline: 3px solid rgba(3, 105, 161, .45) !important; outline-offset: 2px;
}

/* ---------- expanders, alerts, forms ---------- */
[data-testid="stExpander"] details { border-radius: var(--sp-radius); border-color: var(--sp-border);
  background: var(--sp-card); }
[data-testid="stExpander"] summary { font-weight: 500; }
[data-testid="stForm"] { background: var(--sp-card); border: 1px solid var(--sp-border);
  border-radius: var(--sp-radius); padding: 1.5rem; box-shadow: var(--sp-shadow); }
[data-testid="stAlert"] { border-radius: 10px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { border-right: 1px solid #1E293B; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #F8FAFC; font-size: 1rem;
  text-transform: uppercase; letter-spacing: .08em; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #94A3B8; opacity: 1; }

/* sidebar overrides: the global text and card rules assume a light page */
[data-testid="stSidebar"] [data-testid="stText"], [data-testid="stSidebar"] [data-testid="stText"] * {
  color: #F8FAFC; font-weight: 600;
}
[data-testid="stSidebar"] [class*="st-key-card-"] {
  background: #1E293B; border-color: #334155 !important; box-shadow: none;
}

/* chip groups: wrap onto new lines instead of scrolling sideways in narrow columns */
.st-key-chat_suggestion [role="radiogroup"], .st-key-sample_profile [role="radiogroup"] {
  flex-wrap: wrap; overflow: visible; row-gap: .4rem;
}
[data-testid="stButtonGroup"] button { transition: background-color .2s ease, border-color .2s ease; cursor: pointer; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background: var(--sp-card); border: 1px solid var(--sp-border);
  border-radius: var(--sp-radius); padding: .75rem 1rem; }
[data-testid="stChatInput"] textarea { font-size: .95rem; }

/* ---------- motion preferences ---------- */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
""".replace("__FONTS_URL__", FONTS_URL)  # not %-formatting: CSS is full of %

# The one raw-HTML element the app renders: a constant stylesheet. Everything else uses native
# Streamlit components, and tests/test_chat.py checks that this is the only HTML on the page.
STYLESHEET = f"<style>{CSS}</style>"
LOGO = Path(__file__).parent / "assets" / "logo.svg"

STEPS = (
    ("01", "Build your profile", "Import a resume or pick your skills and a target role."),
    ("02", "Get matched", "Hybrid ranking over 47k tech postings, with evidence for every match."),
    ("03", "Close the gaps", "Prioritized skill gaps, courses, and a week-by-week roadmap."),
)


def apply_theme():
    """Inject the global stylesheet and the sidebar logo. Call once per run, before anything else."""
    st.html(STYLESHEET)
    st.logo(str(LOGO), size="large")


def brand(ui=st):
    ui.caption("Career recommender")


def steps(stage: int = 0, ui=st):
    """The three-step header doubles as a progress tracker.

    stage 0: nothing saved yet (step 1 is current) · 1: profile saved (step 2 current) ·
    2: results ready (steps 1-2 done, step 3 current). The state is in the container key, so
    CSS can style it, and in the caption text, so it isn't conveyed by color alone."""
    for index, (column, (number, title, body)) in enumerate(zip(ui.columns(3), STEPS)):
        state = "done" if index < stage else ("current" if index == stage else "todo")
        with column.container(border=True, key=f"card-step-{number}-{state}"):
            ui.caption({"done": f":material/check_circle: {number} · Done", "current": f"{number} · Up next",
                        "todo": number}[state])
            ui.markdown(f"**{title}**")
            ui.caption(body)


def empty_state(icon: str, title: str, body: str, key: str, ui=st):
    """A friendly placeholder card. All arguments must be constants, never user input."""
    with ui.container(border=True, key=f"card-empty-{key}"):
        ui.markdown(f"### :material/{icon}: {title}")
        ui.markdown(body)


def eyebrow(text: str, ui=st):
    """A small label above the page title. `text` must be a constant, never user input."""
    ui.badge(text, icon=":material/auto_awesome:", color="blue")
