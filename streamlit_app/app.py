"""Single-page learning path: Introduction, then Beginner, Intermediate and Advanced."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.sections import intro, beginner, intermediate, advanced

st.set_page_config(page_title="Efficient Transformers Explorer", layout = "wide")

with st.sidebar:
    st.header("Learning path")
    st.markdown(
        "1. [Introduction](#introduction)\n"
        "2. [Beginner: Remember & Understand](#beginner)\n"
        "3. [Intermediate: Apply & Analyze](#intermediate)\n"
        "4. [Advanced: Evaluate & Create](#advanced)"
    )


intro.render()
st.divider()
beginner.render()
st.divider()
intermediate.render()
st.divider()
advanced.render()
