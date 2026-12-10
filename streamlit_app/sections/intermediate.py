"""Compare sentiment predictions and internal activations for one shared sentence."""

import pandas as pd
import streamlit as st

from streamlit_app.charts import draw_heatmap, show_probability_table
from streamlit_app.inference import run_inference
from streamlit_app.metrics import format_memory
from streamlit_app.run_cards import show_run_cards
from streamlit_app.snn_views import show_snn_result, snn_controls, update_snn_inference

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

    "FFN" : "Compare the feed-forward activations after ReLU. The shipped BNN uses binary "
    "weights for both feed-forward projections and keeps the activations in FP32.",
}

METRIC_LABELS = {
    "initial_validation_accuracy" : "Validation accuracy before fine-tuning",
    "validation_accuracy" : "Checkpoint validation accuracy",
    "test_accuracy" : "Test Accuracy",
    "state_size_ratio_vs_fp32" : "Serialized state size relative to the original FP32 checkpoint",
    "estimated_deployment_size_ratio_vs_fp32" : "Estimated deployment parameter size in relation to FP32",
    "binary_weight_fraction" : "Share of parameters counted at one bit in the deployment estimate",

}

BNN_LAYER_LABELS = {
    "q_proj": "query", "k_proj": "key", "v_proj": "value", "out_proj": "attention output",
    "linear1": "first feed-forward", "linear2": "second feed-forward", "classifier": "classifier",
}


def head_label(head_index):
    return f"Head {head_index + 1}"

def use_preset():
    st.session_state["shared_text"] = PRESETS[st.session_state["preset"]]

def run_all(text, model_names):
    results, errors = {}, {}
    for model_name in model_names:
        if model_name == "SNN":
            continue
        try:
            results[model_name] = run_inference(model_name, text)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            errors[model_name] = str(error)
    st.session_state.pop("snn_request", None)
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


def show_prediction(result):
    labels = result["class_labels"]
    st.metric("Prediction", labels[result["prediction"]].capitalize())
    st.metric("Confidence", f"{result['confidence']:.1%}")
    show_probability_table(result)
    if result["metrics"]:
        with st.expander("Saved evaluation metrics"):
            for key, value in result["metrics"].items():
                st.html(f'<p>{METRIC_LABELS[key]}: <span class="explorer-output-value">{value:.2%}</span></p>')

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
        st.caption("Difference from FP32: cyan = lower, white = unchanged, red = higher.")
    draw_heatmap(
        matrix, token_labels, column_labels, x_title, y_title,
        show_column_label=show_column_labels, difference=baseline is not None,
        value_title="Difference" if baseline is not None else "Value",
    )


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

def show_evaluation(results):
    st.subheader("Validation and deployment estimates")
    rows = []
    for model_name, result in results.items():
        metrics = result["evaluation"]
        accuracy = metrics["validation_accuracy"]
        validation_scope = metrics["validation_source"]
        if metrics["validation_examples"] is not None:
            validation_scope += f" ({metrics['validation_examples']:,} examples)"
        rows.append({
            "Variant": model_name,
            "Validation accuracy": f"{accuracy:.2%}" if accuracy is not None else "Unavailable",
            "Validation source": validation_scope if accuracy is not None else "—",
            "Parameter memory (est.)": format_memory(metrics["deployment_bytes"]),
            "Token embedding": metrics["token_embedding_precision"],
            "Token embedding memory": format_memory(metrics["token_embedding_bytes"]),
            "Forward bit ops (est.)": f"{metrics['forward_bit_operations']:,}",
            "Tokens": metrics["tokens"],
            "SNN timesteps": str(metrics["timesteps"] or "—"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Validation accuracy uses the checkpoint's trained settings. "
        "Forward estimates use the submitted token counts and current SNN timesteps."
    )
    with st.expander("How the estimates are calculated"):
        st.write(
            "Parameter memory includes stored weights, biases, and INT8 token row scales. "
            "The shipped INT8 and BNN checkpoints store their token embedding tables at eight bits "
            "and one bit respectively. "
            "The BNN estimate also assumes one bit per binary linear weight. The estimate excludes activations, "
            "backend packing overhead, vocabulary storage, and runtime allocations."
        )
        st.write(
            "Forward bit operations estimate dense linear and attention arithmetic at each variant's "
            "operand widths. Each multiply-accumulate costs the product of the two operand widths "
            "plus the accumulator width. Embedding lookups, nonlinearities, neuron updates, padding, "
            "and visualization work are outside this estimate."
        )


def show_analysis(results, conventional):
    st.subheader("Analyze: what changes inside")
    view_column, head_column, difference_column = st.columns(3)
    view = view_column.radio("What to look at", options=VIEWS, key="intermediate_view")
    head = head_column.radio(
        "Attention head", options=range(NUM_HEADS), format_func=head_label,
        horizontal=True, disabled=view not in VIEWS_HEAD, key="intermediate_head",
    )
    show_difference = difference_column.toggle(
        "Show difference from FP32", key="intermediate_difference",
        disabled=view == "Prediction" or "FP32" not in results,
        help="Subtracts values from the fine-tuned FP32 model when comparing the other conventional variants.",
    )
    st.info(WHAT_TO_NOTICE[view], icon="💡")

    for column, model_name in zip(st.columns(len(conventional)), conventional):
        with column:
            st.markdown(f"#### {model_name}")
            if model_name == "BNN":
                layers = results[model_name]["bnn_config"]["binary_layers"]
                names = ", ".join(BNN_LAYER_LABELS[name] for name in layers)
                embedding = results[model_name]["evaluation"]["token_embedding_precision"]
                st.caption(f"Binary weights in {names}. Token embeddings use {embedding}. Activations and biases use FP32.")
            use_baseline = show_difference and model_name != "FP32" and view != "Prediction"
            show_view(view, head, results[model_name], results.get("FP32") if use_baseline else None)


def render():
    st.header("Apply and Analyze", anchor="intermediate")
    with st.container(border=True, key="lesson-card-compare-input"):
        st.write("Run the same sentence through each variant and compare what happens inside the Transformer.")

        st.selectbox("Start from an example", options=list(PRESETS), key="preset", on_change=use_preset)
        with st.form("shared_input_form"):
            text = st.text_area("Sentence", key="shared_text", placeholder="Type a movie-review sentence here...")
            selected_models = st.multiselect(
                "Variants to compare", options=MODEL_NAMES, default=list(MODEL_NAMES),
                key="intermediate_models",
            )
            submitted = st.form_submit_button("Run all variants", type="primary")

        if submitted:
            if text.strip():
                run_all(text, selected_models)
            else:
                st.warning("Type a sentence or pick an example first.")

        submitted_models = st.session_state.get("submitted_models", ())
        snn_selection = None
        if "SNN" in selected_models or "SNN" in submitted_models:
            with st.expander("SNN settings"):
                snn_selection = snn_controls()

    if "submitted_text" not in st.session_state:
        return

    submitted_text = st.session_state["submitted_text"]
    if "SNN" in submitted_models:
        update_snn_inference(submitted_text, snn_selection)

    saved = st.session_state["inference_results"]
    results = {name: saved[name] for name in submitted_models if name in saved}
    errors = st.session_state["inference_errors"]
    show_run_cards(MODEL_NAMES, results, submitted_models, errors)

    with st.container(border=True, key="lesson-card-predictions"):
        if results:
            st.subheader("Apply: what each variant predicts")
        st.caption("Submitted sentence")
        st.text(submitted_text)
        if any(result["truncated"] for result in results.values()):
            st.caption("Long inputs were truncated to the relevant checkpoint's token limit.")

        for model_name, error in errors.items():
            st.error(f"Could not run {model_name}: {error}")
        if not results:
            return
        show_summary(results)

    with st.container(border=True, key="lesson-card-validation"):
        show_evaluation(results)

    conventional = [name for name in results if name != "SNN"]
    if conventional:
        with st.container(border=True, key="lesson-card-analysis"):
            show_analysis(results, conventional)

    if "SNN" in results:
        with st.container(border=True, key="lesson-card-snn-activity"):
            st.subheader("Analyze SNN activity")
            show_snn_result(results["SNN"])
