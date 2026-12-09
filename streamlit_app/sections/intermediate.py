"""Intermediate (Apply & Analyze): run one sentence through every variant and compare their internals."""

import altair as alt
import pandas as pd
import streamlit as st
import torch

from streamlit_app.charts import draw_heatmap
from streamlit_app.inference import load_model, run_inference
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
    "Negation": "this movie is not bad at all",
    "Mixed feelings": "the acting was fantastic, but the plot was painfully slow",
    "Sarcasm": "great, another 2 hours of my life i will never get back",
}

WHAT_TO_NOTICE = {
    "Prediction": "Do all variants agree? Lower precision usually shows up first as a shift in confidence, "
                  "and only sometimes flips the label. Compare the CPU forward times too.",
    "Attention scores": "Each row is one word asking 'which words should I listen to?'. Binarizing Q and K "
                        "changes these scores directly, so compare FP32 and BNN. The SNN has no softmax: its map "
                        "counts how often a word's query and key spikes fire together.",
    "Q": "Query vectors, one row per word. INT8's differences are small rounding noise; BNN's queries come from "
         "+1/-1 weights. The SNN shows firing rates: how often each neuron spiked across the timesteps.",
    "K": "Key vectors, one row per word. Compare how much each variant's keys drift from FP32.",
    "V": "Value vectors: the information each word passes on. Differences here change what attention blends together.",
    "FFN": "Feed-forward activity. BNN leaves this layer in FP32, so any change you see was passed down from "
           "the binarized attention above it. The SNN's FFN neurons either spike or stay silent.",
    "Weights": "How many distinct values does each variant store? FP32 uses thousands, INT8 at most 255 and "
               "BNN only two (+1 and -1). Fewer distinct values means fewer bits per weight.",
}

METRIC_LABELS = {
    "validation_accuracy": "Validation accuracy",
    "test_accuracy": "Test accuracy",
    "state_size_ratio_vs_fp32": "Serialized state size relative to FP32",
    "estimated_deployment_size_ratio_vs_fp32": "Estimated deployment parameter size relative to FP32",
    "binary_weight_fraction": "Fraction of trainable parameters stored as binary at deployment",
}

SNN_DEEP_DIVE = {
    "Spike raster": show_raster,
    "Membrane potential": show_membrane,
    "Attention over time": show_attention,
    "Sparsity": show_activity,
    "Prediction over time": show_temporal_prediction,
}


def head_label(head_index):
    """Show head 0 as 'Head 1', head 1 as 'Head 2', and so on."""
    return f"Head {head_index + 1}"


def use_preset():
    """Copy the chosen example sentence into the text box."""
    st.session_state["shared_text"] = PRESETS[st.session_state["preset"]]


def run_all(text, model_names, repeats):
    """Run the same text through every selected variant, each at its trained settings."""
    results, errors = {}, {}
    for model_name in model_names:
        try:
            results[model_name] = run_inference(model_name, text, repeats=repeats)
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
    """Pick the tensor that a view displays for FP32, INT8 or BNN."""
    if view == "Attention scores":
        return result["attention_weights"][head]
    if view == "FFN":
        return result["ffn_hidden"]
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
    if model_name == "INT8":
        module = model.linear1 if layer == "FFN 1" else getattr(model, f"{layer.lower()}_proj")
        return module.weight().dequantize()
    if model_name == "BNN":
        if layer == "FFN 1":
            return model.linear1.weight
        return getattr(model, f"{layer.lower()}_proj").binarized_weight()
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
    """Label, confidence, CPU time, both class probabilities and any saved metrics."""
    labels = result["class_labels"]
    st.metric("Prediction", labels[result["prediction"]].capitalize())
    st.metric("Confidence", f"{result['confidence']:.1%}")
    st.metric("CPU forward", f"{result['latency_ms']:.2f} ms")
    st.dataframe(
        pd.DataFrame({
            "Class": [label.capitalize() for label in labels],
            "Probability": [f"{float(value):.1%}" for value in result["probabilities"]],
        }),
        hide_index=True,
    )
    if result.get("metrics"):
        with st.expander("Saved evaluation metrics"):
            for key, value in result["metrics"].items():
                st.write(f"{METRIC_LABELS[key]}: {value:.2%}")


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
            st.caption("Difference from FP32: blue = higher, red = lower, white = unchanged.")

    token_labels = result["token_labels"]
    if view == "Attention scores":
        column_labels, x_title, y_title, show_column_labels = token_labels, "Key token", "Query token", True
    else:
        column_labels = [str(index + 1) for index in range(matrix.shape[-1])]
        x_title = "Hidden neuron" if view == "FFN" else "Feature"
        y_title, show_column_labels = "Token", False

    draw_heatmap(
        matrix, token_labels, column_labels, x_title, y_title,
        show_column_label=show_column_labels, difference=baseline is not None and not is_snn,
        value_title=value_title,
    )


def show_summary(results):
    """One row per variant: prediction, confidence, agreement with FP32 and CPU time, plus a timing chart."""
    baseline = results.get("FP32")
    rows = []
    for model_name, result in results.items():
        row = {
            "Variant": model_name,
            "Prediction": result["class_labels"][result["prediction"]].capitalize(),
            "Confidence": f"{result['confidence']:.1%}",
        }
        if baseline is not None:
            row["Agrees with FP32"] = "Yes" if result["prediction"] == baseline["prediction"] else "No"
        row["CPU forward (ms)"] = round(result["latency_ms"], 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)

    chart = alt.Chart(table).mark_bar().encode(
        x=alt.X("CPU forward (ms):Q", title="Median CPU forward time (ms)"),
        y=alt.Y("Variant:N", sort=None, title=None),
        tooltip=["Variant", "CPU forward (ms)"],
    )
    st.altair_chart(chart)
    st.caption(
        "Measured on this computer's CPU, including the extra work of recording every intermediate value. "
        "PyTorch runs INT8, binary and spiking math with general-purpose code, so these times show the cost "
        "here, not the savings special hardware would give."
    )


def render():
    st.header("Intermediate: Apply & Analyze", anchor="intermediate")
    st.write(
        "Run one sentence through every variant at once. Because they all read exactly the same text, "
        "any difference you see comes from precision or neuron type, not from the input."
    )

    st.selectbox("Start from an example", options=list(PRESETS), key="preset", on_change=use_preset)
    with st.form("shared_input_form"):
        text = st.text_area("Sentence", key="shared_text", placeholder="Type a movie-review sentence here...")
        left, right = st.columns([3, 1])
        selected_models = left.multiselect(
            "Variants to compare", options=MODEL_NAMES, default=list(MODEL_NAMES), key="intermediate_models",
        )
        repeats = right.number_input(
            "Timing runs", min_value=1, max_value=50, value=5, key="timing_runs",
            help="Each forward pass runs this many times and the median time is shown. More runs give steadier numbers.",
        )
        submitted = st.form_submit_button("Run all variants")

    if submitted:
        if text.strip():
            run_all(text, selected_models, repeats)
        else:
            st.warning("Type a sentence or pick an example first.")

    if "submitted_text" not in st.session_state:
        return

    submitted_text = st.session_state["submitted_text"]
    submitted_models = st.session_state["submitted_models"]

    saved = st.session_state["inference_results"]
    results = {name: saved[name] for name in submitted_models if name in saved}
    st.markdown(f"**Input:** {submitted_text}")
    if any(result["truncated"] for result in results.values()):
        st.caption("Long inputs were truncated to each checkpoint's token limit.")
    for model_name, error in st.session_state["inference_errors"].items():
        st.error(f"Could not run {model_name}: {error}")
    if not results:
        return

    st.subheader("Apply: what each variant predicts")
    show_summary(results)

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
        help="Subtracts FP32's values from INT8 and BNN. The SNN measures spikes, so it keeps its own view.",
    )
    st.info(WHAT_TO_NOTICE[view], icon="💡")

    model_names = list(results)
    for column, model_name in zip(st.columns(len(model_names)), model_names):
        with column:
            st.markdown(f"#### {model_name}")
            use_baseline = show_difference and model_name not in ("FP32", "SNN")
            show_view(model_name, view, head, (weight_layer, snn_layer), results[model_name],
                      results.get("FP32") if use_baseline else None)

    if "SNN" in results:
        st.subheader("Analyze: how the SNN behaves over time")
        trained = results["SNN"]["settings"]
        st.caption(
            "These views only exist for the SNN, because its neurons work in timesteps. It runs here at its "
            f"trained settings ({trained.timesteps} timesteps, threshold {trained.threshold:g}, β {trained.beta:g}); "
            "you can change them in the Advanced section."
        )
        deep_dive = st.radio("SNN view", options=list(SNN_DEEP_DIVE), horizontal=True, key="snn_view")
        SNN_DEEP_DIVE[deep_dive](results["SNN"])
