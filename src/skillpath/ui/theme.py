"""Static visual theme for the Streamlit app (design system: Minimalism & Swiss Style).

Only trusted, constant CSS lives here. It never contains user or dataset content, so the
"untrusted content is plain text" rule in presentation.py is unaffected.

Light and dark themes are defined in .streamlit/config.toml, and viewers switch between them in
the app menu. Streamlit applies the switch in the browser without rerunning the script, so this
stylesheet can't branch on the theme. Every color here is either derived from the active theme's
text color (`currentColor` mixed with transparency) or works on both backgrounds:
  muted / body / border / surface   tints of the theme's text color
  accent #0284C7                    borders, indicators, focus rings (>=3:1 on both backgrounds)
  sidebar colors                    fixed, because the sidebar is dark navy in both themes
"""

from pathlib import Path

import streamlit as st

FONTS_URL = ("https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&"
             "family=Fira+Sans:wght@400;500;600;700&display=swap")

CSS = """
@import url('__FONTS_URL__');

/* Theme-agnostic tokens. Streamlit switches light/dark in the browser without rerunning the
   script, so these can't be chosen in Python. Instead they're derived from `currentColor` (the
   active theme's text color, set by Streamlit), which flips automatically. Because the custom
   properties are unregistered, currentColor resolves where each token is used. */
:root {
  --sp-muted: color-mix(in srgb, currentColor 72%, transparent);   /* ~7:1 light, ~8:1 dark */
  --sp-body: color-mix(in srgb, currentColor 88%, transparent);
  --sp-border: color-mix(in srgb, currentColor 13%, transparent);
  --sp-border-strong: color-mix(in srgb, currentColor 24%, transparent);
  --sp-surface: color-mix(in srgb, currentColor 3.5%, transparent);  /* cards: a faint tint in either theme */
  --sp-surface-strong: color-mix(in srgb, currentColor 7%, transparent);
  /* sky-600: >=3:1 against both page backgrounds, so it's used for borders, indicators and focus
     rings only. Accent *text* uses the theme's text color instead, so text contrast never drops. */
  --sp-accent: #0284C7;
  --sp-accent-tint: color-mix(in srgb, #0284C7 14%, transparent);
  --sp-radius: 12px;
  --sp-shadow: 0 1px 2px rgba(2, 6, 23, .06), 0 1px 3px rgba(2, 6, 23, .08);
  --sp-shadow-hover: 0 4px 14px rgba(2, 6, 23, .14);
}

/* ---------- typography ---------- */
html, body, .stApp, .stMarkdown, .stText, button, input, textarea, select,
[data-testid="stWidgetLabel"], [data-testid="stMetric"] {
  font-family: 'Fira Sans', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
code, pre, .sp-mono { font-family: 'Fira Code', ui-monospace, monospace !important; }
.stApp h1 { font-weight: 700; letter-spacing: -0.02em; }
.stApp h2, .stApp h3 { font-weight: 600; letter-spacing: -0.01em; }
/* Streamlit renders captions at 60% opacity (~2.9:1 in light mode); a 72% text tint at full
   opacity meets 4.5:1 in both themes */
[data-testid="stCaptionContainer"] { color: var(--sp-muted); opacity: 1; }

/* st.text is used for all untrusted content: make it readable body copy, not monospace */
[data-testid="stText"], [data-testid="stText"] * {
  font-family: 'Fira Sans', system-ui, sans-serif !important;
  font-size: 0.95rem; line-height: 1.55; color: var(--sp-body);
  white-space: pre-wrap; word-break: break-word;
}

/* ---------- layout ---------- */
.block-container { max-width: 1400px; padding-top: 4.5rem; padding-bottom: 4rem; }

/* cards: containers created with key="card-..." get the class st-key-card-* (stable across
   Streamlit versions, unlike the generated emotion class names) */
[class*="st-key-card-"] {
  background: var(--sp-surface); border-color: var(--sp-border) !important;
  border-radius: var(--sp-radius) !important; box-shadow: var(--sp-shadow);
  transition: box-shadow .2s ease, border-color .2s ease;
}
[class*="st-key-card-job"]:hover, [class*="st-key-card-course"]:hover {
  box-shadow: var(--sp-shadow-hover); border-color: var(--sp-border-strong) !important;
}
/* the card title: first line of the first column in a job card's top row, or the first line of
   a course card (every st.text sits in its own container, so :first-of-type would match all) */
[class*="st-key-card-job"] > [data-testid="stLayoutWrapper"]:first-child [data-testid="stColumn"]:first-child
  [data-testid="stElementContainer"]:first-child [data-testid="stText"],
[class*="st-key-card-course"] > [data-testid="stElementContainer"]:first-child [data-testid="stText"] {
  font-weight: 600; font-size: 1.02rem; color: inherit;
}

/* progress-aware step cards; the state is also spelled out in the caption ("Done", "Up next") */
[class*="st-key-card-step"] [data-testid="stElementContainer"]:first-child [data-testid="stCaptionContainer"] {
  font-family: 'Fira Code', monospace !important; font-weight: 500;
}
[class*="st-key-card-step-"][class*="-current"] {
  border-color: var(--sp-accent) !important; background: var(--sp-accent-tint);
}
[class*="st-key-card-step-"][class*="-current"] [data-testid="stElementContainer"]:first-child [data-testid="stCaptionContainer"] {
  color: inherit;
}
[class*="st-key-card-step-"][class*="-todo"] { opacity: .85; }

/* empty-state cards */
[class*="st-key-card-empty-"] { text-align: center; padding: 2.25rem 1.5rem !important; border-style: dashed !important;
  box-shadow: none; background: transparent; }
[class*="st-key-card-empty-"] h3 { font-size: 1.15rem; display: flex; gap: .5rem; justify-content: center; align-items: center; }
[class*="st-key-card-empty-"] p { color: var(--sp-muted); max-width: 46rem; margin: 0 auto; }

/* ---------- top-level tabs (Matches / Career assistant): large segmented control ---------- */
.st-key-main-tabs .stTabs [role="tablist"] {
  background: var(--sp-surface-strong); border: none; border-radius: 14px; padding: 5px; gap: 4px;
  width: fit-content; margin-bottom: 1rem;
}
.st-key-main-tabs .stTabs [data-testid="stTab"] {
  padding: .7rem 1.4rem; border-radius: 10px; font-size: 1rem; font-weight: 600; color: var(--sp-muted);
  min-height: 44px; border: 1px solid transparent;
  transition: background-color .2s ease, color .2s ease, border-color .2s ease;
}
.st-key-main-tabs .stTabs [data-testid="stTab"]:hover { color: inherit; }
.st-key-main-tabs .stTabs [data-testid="stTab"][aria-selected="true"] {
  background: var(--sp-accent-tint); border-color: var(--sp-accent); color: inherit;
}
.st-key-main-tabs .stTabs .react-aria-SelectionIndicator { display: none; }
/* inner results tabs keep the quiet underline style */
.st-key-main-tabs .st-key-results .stTabs [role="tablist"] {
  background: transparent; border-radius: 0; padding: 0; gap: .25rem; width: auto;
  border-bottom: 1px solid var(--sp-border); margin-bottom: 0;
}
.st-key-main-tabs .st-key-results .stTabs [data-testid="stTab"] {
  padding: .6rem 1rem; border-radius: 0; font-size: .95rem; font-weight: 500; color: var(--sp-muted);
  min-height: auto; background: transparent; border: none;
}
.st-key-main-tabs .st-key-results .stTabs [data-testid="stTab"][aria-selected="true"] { color: inherit;
  background: transparent; }
.st-key-main-tabs .st-key-results .stTabs .react-aria-SelectionIndicator { display: block; }

/* assistant workspace side panel */
[class*="st-key-card-assistant-"] { padding: 1rem 1.1rem !important; }

/* the profile form sits inside the profile expander: one card, not a card in a card */
[data-testid="stForm"] { border: none; box-shadow: none; padding: 0; background: transparent; }

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
  background: var(--sp-surface); border: 1px solid var(--sp-border); border-radius: var(--sp-radius);
  padding: 1rem 1.25rem; box-shadow: var(--sp-shadow);
}
[data-testid="stMetricLabel"] p { color: var(--sp-muted); font-weight: 500; text-transform: uppercase;
  letter-spacing: .06em; font-size: .78rem; }
[data-testid="stMetricValue"] { font-weight: 700; }

/* ---------- tabs (generic) ---------- */
.stTabs [role="tablist"] { gap: .25rem; border-bottom: 1px solid var(--sp-border); }
.stTabs [data-testid="stTab"] { padding: .6rem 1rem; font-weight: 500; color: var(--sp-muted);
  transition: color .2s ease; }
.stTabs [data-testid="stTab"][aria-selected="true"], .stTabs [data-testid="stTab"]:hover { color: inherit; }

/* ---------- buttons (primary colors come from the active Streamlit theme) ---------- */
.stButton button, .stFormSubmitButton button, .stLinkButton a {
  border-radius: 10px; font-weight: 500; min-height: 2.6rem; cursor: pointer;
  transition: background-color .2s ease, border-color .2s ease, box-shadow .2s ease, color .2s ease;
}
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible, input:focus-visible,
textarea:focus-visible, [data-baseweb="select"]:focus-within {
  outline: 3px solid color-mix(in srgb, #0284C7 60%, transparent) !important; outline-offset: 2px;
}

/* ---------- expanders, alerts ---------- */
[data-testid="stExpander"] details { border-radius: var(--sp-radius); border-color: var(--sp-border);
  background: var(--sp-surface); }
[data-testid="stExpander"] summary { font-weight: 500; }
[data-testid="stAlert"] { border-radius: 10px; }

/* ---------- sidebar (dark navy in both themes, so fixed light-on-dark colors are safe) ---------- */
[data-testid="stSidebar"] { border-right: 1px solid #1E293B; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #F8FAFC; font-size: 1rem;
  text-transform: uppercase; letter-spacing: .08em; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #94A3B8; opacity: 1; }
[data-testid="stSidebar"] [data-testid="stText"], [data-testid="stSidebar"] [data-testid="stText"] * {
  color: #F8FAFC; font-weight: 600;
}
[data-testid="stSidebar"] [class*="st-key-card-"] {
  background: rgba(148, 163, 184, .08); border-color: #334155 !important; box-shadow: none;
}

/* chip groups: wrap onto new lines instead of scrolling sideways in narrow columns */
.st-key-chat_suggestion [role="radiogroup"], .st-key-sample_profile [role="radiogroup"] {
  flex-wrap: wrap; overflow: visible; row-gap: .4rem;
}
[data-testid="stButtonGroup"] button { transition: background-color .2s ease, border-color .2s ease; cursor: pointer; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background: var(--sp-surface); border: 1px solid var(--sp-border);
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
LOGO = Path(__file__).parent / "assets" / "logo.svg"                      # sidebar (always dark)
LOGO_COLLAPSED = Path(__file__).parent / "assets" / "logo_collapsed.svg"  # page header, any theme

STEPS = (
    ("01", "Build your profile", "Import a resume or pick your skills and a target role."),
    ("02", "Get matched", "Hybrid ranking over 47k tech postings, with evidence for every match."),
    ("03", "Close the gaps", "Prioritized skill gaps, courses, and a week-by-week roadmap."),
)


def apply_theme():
    """Inject the global stylesheet and the sidebar logo. Call once per run, before anything else."""
    st.html(STYLESHEET)
    # When the sidebar is collapsed the logo moves onto the page background, where the sidebar
    # wordmark's white text would vanish in light mode; the collapsed version sits on its own pill.
    st.logo(str(LOGO), size="large", icon_image=str(LOGO_COLLAPSED))


def brand(ui=st):
    ui.caption("Career recommender")


def steps(stage: int = 0, ui=st, key_suffix: str = ""):
    """The three-step header doubles as a progress tracker.

    stage 0: nothing saved yet (step 1 is current) · 1: profile saved (step 2 current) ·
    2: results ready (steps 1-2 done, step 3 current). The state is in the container key, so
    CSS can style it, and in the caption text, so it isn't conveyed by color alone.
    `key_suffix` lets the header be drawn twice in one run (early, then refreshed)."""
    for index, (column, (number, title, body)) in enumerate(zip(ui.columns(3), STEPS)):
        state = "done" if index < stage else ("current" if index == stage else "todo")
        with column.container(border=True, key=f"card-step-{number}-{state}{key_suffix}"):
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
