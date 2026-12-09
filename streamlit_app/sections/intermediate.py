"""Text-input interfaces for the project's four sentiment models."""

import pandas as pd
import streamlit as st

from data.preprocessing import MAX_LENGTH
from streamlit_app.charts import draw_heatmap
from streamlit_app.inference import SUPPORTED_MODELS, run_inference
from streamlit_app.snn_views import show_snn_result, snn_controls


NUM_HEADS = 2
VIEWS = ("Prediction", "Attention scores", "Q", "K", "V", "FFN")
VIEWS_HEAD = ("Attention scores", "Q", "K", "V")

def head_label(head_index):
    """Show head 0 as "Head 1 and then Head 2 and so on"""
    return f"Head {head_index + 1}"

def contains_text(inputs):
    """true if atleast one text box has something other than spaces in it"""
    return any(text.strip() for text in inputs.values())

def show_view(view, head, result):
    """Render checkpoint predictions or padding-free intermediate tensors."""
    token_labels = result["token_labels"]
    if result["truncated"]:
        st.caption(f"Input was truncated to its first {MAX_LENGTH} tokens.")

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
                        "estimated_deployment_size_ratio_vs_fp32": "Estimated deployment parameter size relative to FP32",
                        "binary_weight_fraction": "Fraction of trainable parameters stored as binary at deployment",
                    }[key]
                    st.write(f"{label}: {value:.2%}")


    elif view == "Attention scores":
        st.caption(f"Normalized attention weights for {head_label(head)}. Rows = queries; columns = keys.")
        draw_heatmap(
            result["attention_weights"][head], token_labels, token_labels,
            "Key token", "Query token",
        )

    elif view == "FFN":
        matrix = result["ffn_hidden"]
        st.caption("Feedforward hidden activations after ReLU.")
        draw_heatmap(
            matrix, token_labels, [str(index + 1) for index in range(matrix.shape[-1])],
            "Hidden neuron", "Token", show_column_label=False,
        )

    elif view in ("Q", "K", "V"):
        matrix = result[view.lower()][head]
        st.caption(f"{view} projection features for {head_label(head)}.")
        draw_heatmap(
            matrix, token_labels, [str(index + 1) for index in range(matrix.shape[-1])],
            "Feature", "Token", show_column_label=False,
        )


def render():
    st.header("Intermediate: Apply & Analyze", anchor = "intermediate")
    st.write("Run a sentence through each variant and compare what happens inside the transformer.")

    left, middle, right = st.columns(3)
    selected_models = left.multiselect(
        "Variants to show", options=SUPPORTED_MODELS, default=list(SUPPORTED_MODELS),
        key="explorer_models",
    )
    view = middle.radio("What to look at", options=VIEWS, key="explorer_view")
    head = right.radio(
        "Attention head", options=range(NUM_HEADS), format_func=head_label,
        horizontal=True, disabled=view not in VIEWS_HEAD, key="explorer_head",
    )

    snn_selection = None
    if "SNN" in selected_models:
        with st.expander("SNN settings"):
            snn_selection = snn_controls()

    with st.form("text_input_form"):
        columns = st.columns(2)
        model_inputs = {}
        for index, model_name in enumerate(selected_models):
            with columns[index%2]:
                model_inputs[model_name] = st.text_area(model_name, placeholder = "Type a sentence or paragraph here", key = f"{model_name.lower()}_text",)
        submitted = st.form_submit_button("Submit")

    if submitted:
        st.session_state["submitted_inputs"] = dict(model_inputs)
        results = {}
        errors = {}

        for model_name, text in model_inputs.items():
            if not text.strip() or model_name == "SNN":
                continue
            try:
                results[model_name] = run_inference(model_name, text)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                errors[model_name] = str(error)

        st.session_state.pop("snn_request", None)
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

        if model_name == "SNN":
            if snn_selection is not None:
                show_snn_result(text, snn_selection)
            continue
        error = st.session_state.get("inference_errors", {}).get(model_name)
        if error:
            st.error(f"Could not run {model_name} : {error}")
            continue
        result = st.session_state.get("inference_results", {}).get(model_name)
        if result is not None:
            show_view(view, head, result)
