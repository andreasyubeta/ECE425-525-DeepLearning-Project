import altair as alt
import pandas as pd
import streamlit as st

from streamlit_app.inference import SUPPORTED_MODELS, run_inference

MODEL_NAMES = ("FP32", "INT8", "BNN", "SNN")
NUM_HEADS = 2
VIEWS = ("Prediction", "Attention scores", "Q", "K", "V", "FFN")
VIEWS_HEAD = ("Attention scores", "Q", "K", "V")


PRESETS = {
    "Type your own": "",
    "Clearly positive": "a wonderful, heartfelt movie with brilliant acting",
    "Clearly negative": "a boring mess with terrible dialogue",
    "Negation" : "this movie is not bad at all",
    "Mixed feelings": "the acting was fantastic, but the plot was painfully slow",
    "Sarcasm" : "great, another 2 hours of my life i wont ever get back"
}

WHAT_TO_NOTICE = {
    "Prediction" : "Do all variants agree? Lower precision usually shows up first as a shift in confidence, "
    "and only sometimes flips the label. Try the negation and sarcasm examples.",

    "Attention scores" : "Each row is one word asking 'which words should I listen to? Binarizing Q and K "
    "changes these scores directly, so compare FP32 and BNN.",

    "Q" : "Query vectors, one row per word. INT8's differences are small rounding noise, BNN's queries come from "
    "+1/-1 weights, so they can look very different.",

    "K" : "Key vectors, one row per word. Compare how much each variants keys drift from FP32.",

    "V" : "Value vectors: the information each word passes on. Differences here change what attention blends together.",

    "FFN" : "Feed-forward activations after ReLU. BNN leaves this layer in FP32, so any change "
    "you see was passed down from the binarized attention above it.",
}

METRIC_LABELS = {
    "validation_accuracy" : "Validation Accuracy",
    "test_accuracy" : "Test Accuracy",
    "state_size_ratio_vs_fp32" : "Serialized state size relative to FP32",
    "estimated_deployment_size_ratio_vs_fp32" : "Estimated deployment parameter size in relation to FP32",
    "binary_weight_fraction" : "Fraction of trainable paramaters stored as binary at deployment",

}

def head_label(head_index):
    return f"Head {head_index + 1}"

def use_preset():
    st.session_state["shared_text"] = PRESETS[st.session_state["preset"]]

def run_all(text, model_names):
    results, errors = {}, {}
    for model_name in model_names:
        if model_name not in SUPPORTED_MODELS:
            continue
        try:
            results[model_name] = run_inference(model_name, text)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            errors[model_name] = str(error)
    st.session_state["submitted_text"] = text
    st.session_state["submitted_models"] = list(model_names)
    st.session_state["inference_results"] = results
    st.session_state["inference_errors"] = errors

def matrix_for(view, head, result):
    if view == "Attention scores" :
        return result["attention_weights"][head]
    if view == "FFN":
        return result ["ffn_hidden"]
    return result[view.lower()][head]


def make_heatmap(matrix, row_labels, column_labels, x_title, y_title, show_column_labels, difference):
    squares= []
    for row_index, row_label in enumerate(row_labels):
        for column_index, column_label in enumerate(column_labels):
            squares.append({
                "row": row_label,
                "column": column_label,
                "value": float(matrix[row_index][column_index])
            })

    if difference:
        scale = alt.Scale(scheme="redblue", domainMid = 0)
    else:
        scale = alt.Scale(scheme = "viridis")

    chart = alt.Chart(pd.DataFrame(squares)).mark_rect().encode(
        x = alt.X("column:O", title = x_title, sort = list(column_labels), axis = alt.Axis(labels=show_column_labels)),
        y = alt.Y("row:O", title = y_title, sort=list(row_labels)),
        color = alt.Color("value:Q", scale = scale, title = "Value"),
        tooltip = ["row", "column", alt.Tooltip("value:Q", format = ".3f")]  
    ).properties(height = max(200,24 * len(row_labels)))

    st.altair_chart(chart)

def show_prediction(result):
    labels = result["class_labels"]
    st.metric("Prediction", labels[result["prediction"]].capitalize())
    st.metric("Confidence", f"{result['confidence']:.1%}")
    st.dataframe(
        pd.DataFrame({
            "Class": [label.capitalize() for label in labels],
            "Probability": [f"{float(value):.1%}" for value in result["probabilities"]]
        }),
        hide_index = True,
    )
    if result["metrics"]:
        with st.expander("Saved evaluation metrics"):
            for key, value in result["metrics"].items():
                st.write(f"{METRIC_LABELS[key]}: {value:.2%}")

def show_view(view, head, result, baseline=None):
    if view == "Prediction":
        show_prediction(result)
        return

    matrix = matrix_for(view, head, result)
    if baseline is not None:
        matrix = matrix - matrix_for(view, head,baseline)

    token_labels = result["token_labels"]
    if view =="Attention scores":
        column_labels = token_labels
        x_title = "Key token"
        show_column_labels = True
        y_title = "Query token"

    else:
        column_labels = [str(index+1) for index in range(matrix.shape[-1])]
        x_title = "Hidden neuron" if view == "FFN" else "Feature"
        y_title = "Token"
        show_column_labels = False

    if baseline is not None:
        st.caption("Difference from FP32: blue = higher, red = lower, white = unchanged.")
    make_heatmap(matrix, token_labels, column_labels, x_title, y_title, show_column_labels, baseline is not None)


def show_summary(results):
    baseline = results.get("FP32")
    rows = []
    for model_name, result in results.items():
        row = {
            "Variant": model_name,
            "Prediction": result["class_labels"][result["prediction"]].capitalize(),
            "Confidence": f"{result['confidence']:.1%}"
        }

        if baseline is not None:
            row["Agrees with FP32"] = "Yes" if result["prediction"] == baseline ["prediction"] else "No"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index = True)

def render():
    st.header("Apply and Analyze", anchor ="intermediate")
    st.write(
        "Run one sentence through each variant at once. because they all read exactly the same text," \
        " any diffrence you see comes from precision or neuron type, not from the input."

    )
    
    st.selectbox("Start from an example", options=list(PRESETS), key="preset", on_change=use_preset)
    with st.form("shared_input_form"):
        text = st.text_area("Sentence", key="shared_text", placeholder="Type a movie-review sentence here...")
        selected_models = st.multiselect("Variants to compare", options=MODEL_NAMES, default=list(MODEL_NAMES))
        submitted = st.form_submit_button("Run all variants")

    if submitted:
        if text.strip():
            run_all(text, selected_models)
        else:
            st.warning("Type a sentence or pick an example first.")

    if "submitted_text" not in st.session_state:
        return

    results = st.session_state["inference_results"]
    st.markdown(f"**Input:** {st.session_state['submitted_text']}")
    if any(result["truncated"] for result in results.values()):
        st.caption("The input was cut off at the model's 32-token limit.")

    for model_name, error in st.session_state["inference_errors"].items():
        st.error(f"Could not run {model_name}: {error}")
    for model_name in st.session_state["submitted_models"]:
        if model_name not in SUPPORTED_MODELS:
            st.info(f"{model_name} will appear here once its model and checkpoint are ready.")
    if not results:
        return

    st.subheader("Apply: what each variant predicts")
    show_summary(results)

    st.subheader("Analyze: what changes inside")
    view_column, head_column, difference_column = st.columns(3)
    view = view_column.radio("What to look at", options=VIEWS, key="intermediate_view")
    head = head_column.radio("Attention head", options=range(NUM_HEADS), format_func=head_label,
                             horizontal=True, disabled=view not in VIEWS_HEAD, key="intermediate_head")
    show_difference = difference_column.toggle(
        "Show difference from FP32", key="intermediate_difference",
        disabled=view == "Prediction" or "FP32" not in results,
        help="Subtracts FP32's values, so you see only what the variant changed.",
    )
    st.info(WHAT_TO_NOTICE[view], icon="💡")

    model_names = list(results)
    for column, model_name in zip(st.columns(len(model_names)), model_names):
        with column:
            st.markdown(f"#### {model_name}")
            use_baseline = show_difference and model_name != "FP32" and view != "Prediction"
            show_view(view, head, results[model_name], results["FP32"] if use_baseline else None)

    with st.expander("SNN settings"):
        st.caption("SNN inference is not available yet.")
        st.slider("Timesteps", min_value=1, max_value=8, value=2, disabled=True,
                  help="How many simulation steps the spiking network runs")
        st.slider("Threshold", min_value=0.1, max_value=2.0, value=1.0, disabled=True,
                  help="The firing threshold for the spiking neurons")