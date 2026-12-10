"""Text-input interfaces for the project's four sentiment models."""

from base64 import b64encode
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.sections import advanced, beginner, intermediate, intro

PAGE_TITLE = "Efficient Transformers Explorer"
ASSETS_DIR = Path(__file__).with_name("assets")
NAVIGATION = (
    ("introduction", "Introduction", "red-pin.png"),
    ("beginner", "Remember and Understand", "brain.png"),
    ("intermediate", "Apply and Analyze", "magnifying-glass.png"),
    ("advanced", "Evaluate and Create", "lightbulb.png"),
)


def icon_data_url(filename):
    encoded = b64encode((ASSETS_DIR / filename).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


st.set_page_config(page_title=PAGE_TITLE, layout="wide", initial_sidebar_state="expanded")

navigation_links = "\n".join(
    f'<a href="#{anchor}" aria-label="{label}" title="{label}">'
    f'<img src="{icon_data_url(icon)}" alt=""><span class="explorer-nav-label">{label}</span></a>'
    for anchor, label, icon in NAVIGATION
)
with st.sidebar:
    st.html(
        f"""
        <details class="explorer-nav-toggle">
            <summary aria-label="Toggle navigation labels" aria-controls="explorer-section-links"
                title="Toggle navigation labels"></summary>
        </details>
        <nav id="explorer-section-links" class="explorer-nav" aria-label="Learning path">
            {navigation_links}
        </nav>
        """
    )

st.html(
    f"<style>{(ASSETS_DIR / 'explorer.css').read_text(encoding='utf-8')}</style>"
    f"""
    <header>
        <div class="explorer-title">
            <h1>{PAGE_TITLE}</h1>
            <img src="{icon_data_url('cpu.png')}" alt="" width="144" height="140">
        </div>
    </header>
    """
)

beginner.show_quiz_progress()
intro.render()
st.divider()
beginner.render()
st.divider()
intermediate.render()
st.divider()
advanced.render()
