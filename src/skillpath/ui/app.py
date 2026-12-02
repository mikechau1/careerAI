"""Run from the repository: streamlit run src/skillpath/ui/app.py"""

import streamlit as st

from skillpath.ui.dashboard import render_dashboard


def main():
    st.set_page_config(page_title="SkillPath AI", layout="wide")
    render_dashboard()


if __name__ == "__main__":
    main()
