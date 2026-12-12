"""Compare sentiment predictions and internal activations for one shared sentence."""

import altair as alt
import pandas as pd
import streamlit as st
import torch

from streamlit_app.charts import draw_heatmap, show_probability_table
from streamlit_app.inference import load_model, run_inference
from streamlit_app.metrics import format_memory
from streamlit_app.run_cards import show_run_cards
from streamlit_app.snn_views import (
    LOAD_ERRORS, show_activity, show_attention, show_membrane, show_raster, show_temporal_prediction,
)

MODEL_NAMES = ("FP32", "INT8", "BNN", "SNN")
VIEWS = ("Prediction", "Attention scores", "Q", "K", "V", "FFN", "Weights")
VIEWS_HEAD = ("Attention scores", "Q", "K", "V")
WEIGHT_LAYERS = ("Q", "K", "V", "FFN 1")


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

    "Attention scores" : "Each row is one word asking 'which words should I listen to?' Binarizing Q and K "
    "changes these scores directly, so compare FP32 and BNN. The SNN has no softmax: its map counts how "
    "often a word's query and key spikes fire together.",

    "Q" : "Query vectors, one row per word. INT8's differences are small rounding noise, BNN's queries come from "
    "+1/-1 weights, so they can look very different. The SNN shows firing rates: how often each neuron spiked.",

    "K" : "Key vectors, one row per word. Compare how much each variant's keys drift from FP32.",

    "V" : "Value vectors: the information each word passes on. Differences here change what attention blends together.",

    "FFN" : "Compare the feed-forward activations after ReLU. The shipped BNN uses binary "
    "weights for both feed-forward projections and keeps the activations in FP32. "
    "The SNN's feed-forward neurons either spike or stay silent.",

    "Weights" : "How many distinct values does each variant store? FP32 uses thousands, INT8 at most 255 and "
    "BNN only two (+1 and -1). Fewer distinct values means fewer bits per weight.",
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

# Each choice in the dropdown maps to one of the SNN views from snn_views.py
SNN_DEEP_DIVE = {
    "Spike raster": show_raster,
    "Membrane potential": show_membrane,
    "Attention co-activation": show_attention,
    "Sparsity": show_activity,
    "Temporal prediction": show_temporal_prediction,
}


def head_label(head_index):
    return f"Head {head_index + 1}"

def use_preset():
    st.session_state["shared_text"] = PRESETS[st.session_state["preset"]]

def run_all(text, model_names):
    """Run the same text through every selected variant, each at its trained settings."""
    results, errors = {}, {}
    for model_name in model_names:
        try:
            results[model_name] = run_inference(model_name, text)
        except LOAD_ERRORS as error:
            errors[model_name] = str(error)
    st.session_state["submitted_text"] = text
    st.session_state["submitted_models"] = list(model_names)
    st.session_state["inference_results"] = results
    st.session_state["inference_errors"] = errors


def head_count(model_name, result):
    """FP32, INT8 and BNN have 2 attention heads; the SNN has its own number."""
    if model_name == "SNN":
        return next(iter(result["attention"].values())).shape[1]
    return result["attention_weights"].shape[0]


def matrix_for(view, head, result):
    if view == "Attention scores" :
        return result["attention_weights"][head]
    if view == "FFN":
        return result ["ffn_hidden"]
    return result[view.lower()][head]


def snn_matrix_for(view, head, layer, result):
    """Turn the SNN's spikes into the same [token x feature] shape as the other variants.

    Spikes have shape [timesteps, tokens, neurons]. Averaging over timesteps gives each
    neuron's firing rate: the fraction of timesteps it spiked.
    """
    if view == "Attention scores":
        return result["attention"][layer][:, head].float().mean(dim=0)
    if view == "FFN":
        return result["spikes"][f"{layer} / FFN hidden"].float().mean(dim=0)
    rates = result["spikes"][f"{layer} / {view}"].float().mean(dim=0)
    width = rates.shape[-1] // head_count("SNN", result)
    return rates[:, head * width:(head + 1) * width]


def weights_for(model_name, layer, snn_layer):
    """The stored weights of one layer, exactly as each variant computes with them."""
    model = load_model(model_name).model
    if model_name == "FP32":
        if layer == "FFN 1":
            return model.encoder.linear1.weight
        return model.encoder.self_attn.in_proj_weight.chunk(3)["QKV".index(layer)]
    if model_name in ("INT8", "BNN"):
        name = "linear1" if layer == "FFN 1" else f"{layer.lower()}_proj"
        module = getattr(model, name)
        if model_name == "INT8":
            return module.weight().dequantize()
        return module.binarized_weight() if name in model.binary_layers else module.weight
    block = model.blocks[int(snn_layer.split()[-1]) - 1]
    if layer == "FFN 1":
        return block.ffn_up.weight
    return block.attention.qkv.weight.chunk(3)["QKV".index(layer)]


def show_weights(model_name, layer, snn_layer):
    """Histogram of one layer's weights plus how many distinct values it uses."""
    with torch.no_grad():
        weights = weights_for(model_name, layer, snn_layer).detach().flatten().float()
    st.metric("Distinct values", f"{weights.unique().numel():,}")
    chart = alt.Chart(pd.DataFrame({"Weight": weights.tolist()})).mark_bar().encode(
        x=alt.X("Weight:Q", bin=alt.Bin(maxbins=60)),
        y=alt.Y("count():Q", title="Number of weights"),
    )
    st.altair_chart(chart)


def show_prediction(result):
    labels = result["class_labels"]
    st.metric("Prediction", labels[result["prediction"]].capitalize())
    st.metric("Confidence", f"{result['confidence']:.1%}")
    show_probability_table(result)
    if result.get("metrics"):
        with st.expander("Saved evaluation metrics"):
            for key, value in result["metrics"].items():
                st.html(f'<p>{METRIC_LABELS[key]}: <span class="explorer-output-value">{value:.2%}</span></p>')


def show_view(model_name, view, head, layers, result, baseline=None):
    """Draw one variant's column. With a baseline, conventional variants show their difference from it."""
    weight_layer, snn_layer = layers
    if view == "Prediction":
        show_prediction(result)
        return
    if view == "Weights":
        show_weights(model_name, weight_layer, snn_layer)
        return
    if view in VIEWS_HEAD and head >= head_count(model_name, result):
        st.caption(f"{model_name} has only {head_count(model_name, result)} attention heads.")
        return

    is_snn = model_name == "SNN"
    if is_snn:
        matrix = snn_matrix_for(view, head, snn_layer, result)
        value_title = "Co-activation" if view == "Attention scores" else "Firing rate"
        st.caption(f"{snn_layer}, averaged over {len(result['spikes_per_timestep'])} timesteps.")
    else:
        matrix = matrix_for(view, head, result)
        value_title = "Value"
        if baseline is not None:
            matrix = matrix - matrix_for(view, head, baseline)
            value_title = "Difference"
            st.caption("Difference from FP32: cyan = lower, white = unchanged, red = higher.")

    token_labels = result["token_labels"]
    if view =="Attention scores":
        column_labels, x_title, y_title, show_column_labels = token_labels, "Key token", "Query token", True
    else:
        column_labels = [str(index+1) for index in range(matrix.shape[-1])]
        x_title = "Hidden neuron" if view == "FFN" else "Feature"
        y_title, show_column_labels = "Token", False

    draw_heatmap(
        matrix, token_labels, column_labels, x_title, y_title,
        show_column_label=show_column_labels, difference=baseline is not None and not is_snn,
        value_title=value_title,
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
        "Forward estimates use the submitted token counts and the SNN's trained timesteps."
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


def show_analysis(results):
    st.subheader("Analyze: what changes inside")
    view_column, head_column, option_column, difference_column = st.columns(4)
    view = view_column.radio("What to look at", options=VIEWS, key="intermediate_view")
    max_heads = max(head_count(name, result) for name, result in results.items())
    head = head_column.radio(
        "Attention head", options=range(max_heads), format_func=head_label,
        disabled=view not in VIEWS_HEAD, key="intermediate_head",
    )
    weight_layer = option_column.selectbox(
        "Weight layer", WEIGHT_LAYERS, disabled=view != "Weights", key="intermediate_weight_layer",
    )
    snn_layer = "Layer 1"
    if "SNN" in results:
        snn_layer = option_column.selectbox(
            "SNN encoder layer", tuple(results["SNN"]["attention"]), key="intermediate_snn_layer",
            help="The SNN stacks two encoder layers; the other variants have one.",
        )
    show_difference = difference_column.toggle(
        "Show difference from FP32", key="intermediate_difference",
        disabled=view in ("Prediction", "Weights") or "FP32" not in results,
        help="Subtracts the fine-tuned FP32 model's values from INT8 and BNN. The SNN measures spikes, so it keeps its own view.",
    )
    st.info(WHAT_TO_NOTICE[view], icon="💡")

    for column, model_name in zip(st.columns(len(results)), results):
        with column:
            st.markdown(f"#### {model_name}")
            if model_name == "BNN":
                layers = results[model_name]["bnn_config"]["binary_layers"]
                names = ", ".join(BNN_LAYER_LABELS[name] for name in layers)
                embedding = results[model_name]["evaluation"]["token_embedding_precision"]
                st.caption(f"Binary weights in {names}. Token embeddings use {embedding}. Activations and biases use FP32.")
            use_baseline = show_difference and model_name not in ("FP32", "SNN")
            show_view(model_name, view, head, (weight_layer, snn_layer), results[model_name],
                      results.get("FP32") if use_baseline else None)


def show_snn_over_time(result):
    st.subheader("Analyze SNN activity over time")
    trained = result["settings"]
    st.caption(
        "These views only exist for the SNN, because its neurons work in timesteps. It runs here at its "
        f"trained settings ({trained.timesteps} timesteps, threshold {trained.threshold:g}, β {trained.beta:g}); "
        "you can change them in Evaluate and Create."
    )
    view = st.radio("SNN visualization", options=list(SNN_DEEP_DIVE), horizontal=True, key="snn_view")
    SNN_DEEP_DIVE[view](result)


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

    if "submitted_text" not in st.session_state:
        return

    submitted_text = st.session_state["submitted_text"]
    submitted_models = st.session_state["submitted_models"]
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

    with st.container(border=True, key="lesson-card-analysis"):
        show_analysis(results)

    if "SNN" in results:
        with st.container(border=True, key="lesson-card-snn-activity"):
            show_snn_over_time(results["SNN"])
