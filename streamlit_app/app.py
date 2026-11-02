"""Text-input interfaces for the project's four sentiment models."""

from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.inference import SUPPORTED_MODELS, run_inference

st.set_page_config(page_title="ECE425-525 Deep Text Input", layout = "centered")

MODEL_NAMES = ("FP32", "INT8", "SNN", "BNN")

MAX_LENGTH = 32
EMBED_DIM = 64
NUM_HEADS = 2
FF_DIM = 128
HEAD_DIM = EMBED_DIM // NUM_HEADS
CLASS_NAMES = ("Negative", "Positive")
VIEWS = ("Prediction", "Attention scores", "Q", "K", "V", "FFN")
VIEWS_HEAD = ("Attention scores", "Q", "K", "V")

def head_label(head_index):
    """Show head 0 as "Head 1 and then Head 2 and so on"""
    return f"Head {head_index + 1}"

def contains_text(inputs):
    """true if atleast one text box has something other than spaces in it"""
    return any(text.strip() for text in inputs.values())

def draw_heatmap(matrix, row_labels,column_labels, x_title, y_title, show_column_label = True):
    """Draws a heatmap with the given matrix, row labels, and column labels."""
    #Not called yet until we have real outputs

    squares = []
    for row_index, row_label in enumerate(row_labels):
        for col_index, col_label in enumerate(column_labels):
            squares.append({
                "row" : row_label,
                "column" : col_label,
                "value" : float(matrix[row_index][col_index])   
            })

    table = pd.DataFrame(squares)

    x_axis = alt.X("column:O", title = x_title, sort=list(column_labels), axis=alt.Axis(labels=show_column_label))
    y_axis = alt.Y("row:O", title = y_title, sort=list(row_labels))
    color = alt.Color("value:Q", scale=alt.Scale(scheme="viridis"))
    hover_text = ["row", "column", alt.Tooltip("value:Q", format=".3f")]

    chart = alt.Chart(table).mark_rect().encode(
        x=x_axis,
        y=y_axis,
        color=color,
        tooltip=hover_text
    )
    chart = chart.properties(height=max(200,24 * len(row_labels)))
    st.altair_chart(chart)
    
def show_view(view, head, result):
    """Shows the spot for whichever view is selected in the sidebar"""


    if view == "Prediction":
        labels = result["class_labels"]
        left_column, right_column = st.columns(2)
        left_column.metric("Prediction", labels[result["prediction"]].capitalize())
        right_column.metric("Confidence", f"{result['confidence']:.1%}")
        st.dataframe(
            pd.DataFrame({
                "Class": [label.capitalize() for label in labels],
                "Probability": [f"{float(value):.1%}" for value in result["probabilities"]],
            }),
            hide_index=True,
        )
        if result["metrics"]:
            with st.expander("Saved evaluation metrics"):
                for key, value in result["metrics"].items():
                    label = {
                        "validation_accuracy": "Validation accuracy",
                        "test_accuracy": "Test accuracy",
                        "state_size_ratio_vs_fp32": "Serialized state size relative to FP32",
                    }[key]
                    st.write(f"{label}: {value:.2%}")


    elif view == "Attention scores":
        #TODO ATTENTION HEATMAP
        #Needs the attention weights for this head
        st.caption("Row = Q\nColumn = K")
        st.info(f"Attention heatmap for {head_label(head)} will appear here.")

    elif view == "FFN":
        #TODO: FFN HEATMAP
        #Needs the ff hidden activations after Relu SHAPE: [T, FF_DIM]
        #Call this when done
        #draw_heatmap(ffn, token_labels, neuron_labels, 
        #    "Hidden neuron", "token", show_column_labels=False)
        st.caption(f"Hidden activations in the feedforward block (64 -> {FF_DIM} -> 64).")
        st.info("FFN heatmap will appear here")

    elif view in ("Q", "K", "V"):
        #TODO: Q/K/V ATTENTION HEATMAP
        #Needs the attention weights for this view shape: [T,HEAD_DIM]
        #Call this when done
        #draw_heatmap(matrix, token_labels, feature_labels, 
        #    "Feature", "Token", show_column_labels=False)
        st.caption(f"Attention scores for {view} will appear here.")
        st.info("Attention heatmap will appear here.")


with st.sidebar:
    st.header("Display")

    selected_models = st.multiselect("Models to show", options=MODEL_NAMES, default=list(MODEL_NAMES))

    view = st.radio("What to look at", options=VIEWS)
    head = st.radio("Attention head", options=range(NUM_HEADS), format_func=head_label, horizontal = True, disabled = view not in VIEWS_HEAD )

    st.header("SNN settings")
    snn_is_selected = "SNN" in selected_models

    #TODO: pass timesteps and threshhold into the SNN model when its connected
    timesteps = st.slider("Timesteps", min_value=1, max_value=8, value=2, disabled = not snn_is_selected, 
                            help = "How many simulation steps the spiking network runs")

    threshold = st.slider("Threshold", min_value=0.1, max_value=2.0, value=1.0, disabled = not snn_is_selected,
                            help = "The firing threshold for the spiking neurons")

st.title("Transformer Explorer")
st.write("Enter text and submit it to explore sentiment predictions. FP32 and INT8 are available.")

with st.form("text_input_form"):
    columns = st.columns(2)
    model_inputs = {}
    for index, model_name in enumerate(selected_models):
        with columns[index % 2]:
            model_inputs[model_name] = st.text_area(
                model_name,
                placeholder="Type a sentence or paragraph here...",
                key=f"{model_name.lower()}_text",
            )
    submitted = st.form_submit_button("Submit")

if submitted:
    st.session_state["submitted_inputs"] = dict(model_inputs)
    results = {}
    errors = {}
    for model_name, text in model_inputs.items():
        if not text.strip() or model_name not in SUPPORTED_MODELS:
            continue
        try:
            results[model_name] = run_inference(model_name, text)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            errors[model_name] = str(error)
    st.session_state["inference_results"] = results
    st.session_state["inference_errors"] = errors

saved_inputs = st.session_state.get("submitted_inputs", {})

if submitted and not contains_text(model_inputs):
    st.warning("Enter text for at least one model.")

for model_name in selected_models:
    text = saved_inputs.get(model_name, "")
    if not text.strip():
        continue

    st.subheader(f"{model_name} input")
    st.text(text)

    if model_name not in SUPPORTED_MODELS:
        st.info(f"{model_name} inference will be available once its model and checkpoint are ready.")
        continue
    error = st.session_state.get("inference_errors", {}).get(model_name)
    if error:
        st.error(f"Could not run {model_name}: {error}")
        continue
    result = st.session_state.get("inference_results", {}).get(model_name)
    if result is not None:
        show_view(view, head, result)
