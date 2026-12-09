"""Text-input interfaces for the project's four sentiment models."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.sections import intro, beginner, intermediate, advanced

st.set_page_config(page_title= "Binary NN, Spiking NN, and FP32/Int8 Explorer", layout = "wide")

with st.sidebar:
    st.header("Learning path")
    st.markdown(
        "1. Introduction\n"
        "2. Remember and Understand\n"
        "3. Apply and Analyze\n"
        "4. Evaluate and Create\n"
    )


intro.render()
st.divider()
beginner.render()
st.divider()
intermediate.render()
st.divider()
advanced.render()
