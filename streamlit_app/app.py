"""Text-input interfaces for the project's four sentiment models."""

import re
import zlib

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ECE425-525 Deep Text Input", layout = "centered")

# TODO: MODEL PARAMETERS / CHECKPOINT LOADING
# Store trained checkpoints in streamlit_app/checkpoints/, for example:
#   FP32 -> fp32.pt (architecture in FP-32/model.py: FP32SentimentTransformer)
#   INT8 -> int8.pt (future quantized architecture in INT8/model.py)
#   SNN  -> snn.pt  (future spiking architecture in SNN/model.py)
#   BNN  -> bnn.pt  (future binary-weight architecture in BNN/model.py)
# Resolve paths relative to Path(__file__).resolve().parent, so loading also
# works when Streamlit is launched from a different working directory.
#
# Add a loader here, decorated with @st.cache_resource, to avoid reloading
# parameters on every interaction. Import torch and the model definitions there
# once inference is implemented, and add their dependencies to requirements.txt.
# Instantiate each model with the SAME architecture settings used in training
# (vocab_size=6000, max_length=32, embed_dim=64, num_heads=2, ff_dim=128 for FP32).
# Vocabulary size and sequence length come from data/preprocessing.py;
# FP32 architecture settings are defined in FP-32/model.py.
# Load a checkpoint saved by FP-32/train.py:
#   checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
#   model = FP32SentimentTransformer()
#   model.load_state_dict(checkpoint["model_state_dict"])
#   model.eval()
# Restore the saved vocabulary rather than fitting it on the entered text:
#   from data.preprocessing import DEFAULT_VOCABULARY_PATH, Vocabulary
#   vocabulary = Vocabulary.load(DEFAULT_VOCABULARY_PATH)
# Ensure the project root is on sys.path before importing data.preprocessing.
# Return the model and vocabulary from the cached loader.
# INT8 must recreate the same quantization configuration before restoring its
# quantized checkpoint; converting FP32 weights with .to(torch.int8) is not enough.
# SNN must also restore its neuron settings and simulation timestep count.
# BNN must use its binary-weight layers and the checkpoint format used in training.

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
    
def show_view(view, head):
    """Shows the spot for whichever view is selected in the sidebar"""


    if view == "Prediction":
        #Run the model, softmax the logits into neg or positive
        #probabilities, and then replace the dashes below with the predicted class
        #and its probability

        left_column, right_column = st.columns(2)
        left_column.metric("Prediction", "--")
        right_column.metric("Confidence", "--")
        st.info("Prediction and confidence appear once a model is connected")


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
st.write("Enter text for any of the models and submit it to preview your input.")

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
    st.session_state["submitted_inputs"] = model_inputs

saved_inputs = st.session_state.get("submitted_inputs", {})

if submitted and not contains_text(model_inputs):
    st.warning("Enter text for atleast one model")

for model_name in selected_models:
    text = saved_inputs.get(model_name, "")
    if not text.strip():
        continue

    st.subheader(f"{model_name} input")
    st.text(text)

            # TODO: MODEL INFERENCE
            # Use model_name to select that model's cached loader/checkpoint.
            # Encode this field's text using the saved training vocabulary and
            # the SAME tokenizer, padding, and truncation (32 tokens for FP32):
            #   input_ids = vocabulary.batch_encode([text])
            #   with torch.no_grad():
            #       probabilities = model(input_ids).softmax(dim=-1)
            # Display the predicted label and probability here; the current
            # FP32 class order is [negative, positive]. Keep input IDs on the
            # same device as the model. For SNN, reset neuron state for each new
            # input and aggregate outputs over its configured timesteps before
            # computing the prediction.
    if model_name == "SNN":
        st.caption(f"SNN settings: {timesteps} timesteps, threshold {threshold:.1f}")

    show_view(view, head)
