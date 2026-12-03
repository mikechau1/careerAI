"""Run from the repository: streamlit run src/skillpath/ui/app.py"""

import streamlit as st

from skillpath.ui.dashboard import render_dashboard
from skillpath.ui.theme import apply_theme


def main():
    st.set_page_config(page_title="SkillPath AI", layout="wide", page_icon=":material/trending_up:")
    apply_theme()
    render_dashboard()


if __name__ == "__main__":
    main()
