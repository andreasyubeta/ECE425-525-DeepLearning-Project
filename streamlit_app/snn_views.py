"""Checkpoint controls and visualizations for actual spiking inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from typing import TYPE_CHECKING

import altair as alt
import pandas as pd
import streamlit as st

from streamlit_app.charts import OUTPUT_HIGH, draw_heatmap, output_scale, show_probability_table
from streamlit_app import inference
from streamlit_app.inference import LoadedModel, load_model, run_snn_inference

if TYPE_CHECKING:
    from SNN.model import NeuronSettings

TRAIN_COMMAND = "python -m SNN.Train"
LOAD_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, EOFError, UnpicklingError)


@dataclass(frozen=True)
class SNNSelection:
    path: Path
    revision: tuple[int, int]
    loaded: LoadedModel
    settings: NeuronSettings


def snn_controls() -> SNNSelection | None:
    paths = sorted(inference.CHECKPOINT_DIRECTORY.glob("snn*.pt"))
    if not paths:
        st.info(f"Train an SNN with `{TRAIN_COMMAND}` or add an `snn*.pt` checkpoint to the checkpoints directory.")
        return None

    path = st.selectbox("SNN checkpoint", paths, format_func=lambda entry: entry.name, key="snn_checkpoint")
    try:
        stamp = path.stat()
        revision = (stamp.st_mtime_ns, stamp.st_size)
        loaded = load_model("SNN", path)
    except LOAD_ERRORS as error:
        st.error(f"Could not load {path.name}: {error}")
        return None

    from SNN.model import MAX_TIMESTEPS, NeuronSettings

    trained = loaded.model.config.neurons
    prefix = f"snn_{path.name}_{revision[0]}"
    keys = {name: f"{prefix}_{name}" for name in ("timesteps", "threshold", "beta")}

    def reset():
        for name, key in keys.items():
            st.session_state[key] = getattr(trained, name)

    for name, key in keys.items():
        st.session_state.setdefault(key, getattr(trained, name))

    st.caption(f"Trained checkpoint loaded · Epoch {loaded.metadata['epoch']}")
    st.button("Restore trained settings", type="primary", on_click=reset, key="snn_reset")
    timesteps = st.slider("Timesteps", 1, MAX_TIMESTEPS, key=keys["timesteps"])
    threshold = st.slider(
        "Firing threshold", min(0.1, trained.threshold), max(3.0, trained.threshold),
        step=0.05, key=keys["threshold"],
    )
    beta = st.slider("Membrane decay β", 0.0, 1.0, step=0.01, key=keys["beta"])
    settings = NeuronSettings(timesteps=timesteps, threshold=threshold, beta=beta)
    st.caption("Trained and current settings")
    st.dataframe(pd.DataFrame(
        [
            ("Timesteps", trained.timesteps, settings.timesteps),
            ("Firing threshold", trained.threshold, settings.threshold),
            ("Membrane decay β", trained.beta, settings.beta),
        ], columns=["Parameter", "Trained", "Current"],
    ), hide_index=True)
    if settings != trained:
        st.warning("Experimental settings differ from training and may reduce accuracy.")
    return SNNSelection(path, revision, loaded, settings)


def update_snn_inference(text: str, selection: SNNSelection | None) -> None:
    """Refresh the submitted result before the shared predictions are rendered."""
    results = st.session_state["inference_results"]
    errors = st.session_state["inference_errors"]
    if selection is None:
        st.session_state.pop("snn_request", None)
        results.pop("SNN", None)
        errors.pop("SNN", None)
        return

    request = (text, selection.path, selection.revision, selection.settings)
    if request != st.session_state.get("snn_request"):
        results.pop("SNN", None)
        errors.pop("SNN", None)
        try:
            results["SNN"] = run_snn_inference(selection.loaded, text, selection.settings)
        except LOAD_ERRORS as error:
            errors["SNN"] = str(error)
        st.session_state["snn_request"] = request


def show_snn_result(result: dict) -> None:
    if result["truncated"]:
        st.caption(f"Input was truncated to its first {result['max_length']} tokens.")
    st.caption("Tokens · " + " · ".join(result["token_labels"]))
    prediction, confidence, latency = st.columns(3)
    prediction.metric("SNN prediction", result["class_labels"][result["prediction"]].capitalize())
    confidence.metric("Confidence", f"{result['confidence']:.1%}")
    latency.metric("Instrumented CPU forward", f"{result['latency_ms']:.1f} ms")
    show_probability_table(result)

    view = st.radio(
        "SNN visualization",
        ("Spike raster", "Membrane potential", "Attention co-activation", "Sparsity", "Temporal prediction"),
        horizontal=True, key="snn_view",
    )
    if view == "Spike raster":
        show_raster(result)
    elif view == "Membrane potential":
        show_membrane(result)
    elif view == "Attention co-activation":
        show_attention(result)
    elif view == "Sparsity":
        show_activity(result)
    else:
        show_temporal_prediction(result)


def select_neural_data(result, key):
    first, second, third = st.columns(3)
    names = tuple(result["spikes"])
    layers = tuple(dict.fromkeys(name.split(" / ")[0] for name in names))
    layer = first.selectbox("Spiking layer", layers, key=f"{key}_layer")
    stages = tuple(name for name in names if name.split(" / ")[0] == layer)
    stage = second.selectbox(
        "Spiking sublayer", stages, format_func=lambda name: name.split(" / ")[-1], key=f"{key}_stage",
    )
    labels = result["token_labels"]
    token = third.selectbox("Token", range(len(labels)), format_func=labels.__getitem__, key=f"{key}_token")
    return stage, token


def show_raster(result):
    stage, token = select_neural_data(result, "raster")
    spikes = result["spikes"][stage][:, token]
    width = spikes.shape[-1]
    start = st.slider("First neuron", 1, width, 1, key=f"raster_start_{width}") if width > 1 else 1
    end = min(start + 31, width)
    visible = spikes[:, start - 1:end]
    st.caption(f"0 indicates no spike. 1 indicates a spike. Visible firing rate {float(visible.mean()):.1%}.")
    draw_heatmap(
        visible.T, [str(index) for index in range(start, end + 1)],
        [str(index) for index in range(1, len(spikes) + 1)],
        "Simulation timestep", "Neuron", domain=[0, 1], value_title="Spike",
    )


def output_traces(chart, *, y, series, value, tooltip, domain=None):
    chart = chart.encode(
        x=alt.X("Timestep:Q", axis=alt.Axis(tickMinStep=1)), y=y, tooltip=tooltip,
    )
    lines = chart.mark_line(color="#74808d").encode(strokeDash=f"{series}:N")
    points = chart.mark_point(filled=True, opacity=1, stroke="#526170", strokeWidth=0.75).encode(
        color=alt.Color(f"{value}:Q", scale=output_scale(domain=domain)),
    )
    return lines + points


def show_membrane(result):
    stage, token = select_neural_data(result, "membrane")
    width = result["spikes"][stage].shape[-1]
    neuron = st.number_input("Neuron index", 1, width, 1, key=f"membrane_neuron_{width}") - 1
    spikes = result["spikes"][stage][:, token, neuron]
    membrane = result["membranes"][stage][:, token, neuron]
    threshold = result["settings"].threshold
    data = pd.DataFrame({
        "Timestep": range(1, len(spikes) + 1), "Post-reset": membrane.tolist(),
        "Before reset": (membrane + spikes * threshold).tolist(), "Spike": spikes.tolist(),
    })
    x = alt.X("Timestep:Q", axis=alt.Axis(tickMinStep=1))
    chart = alt.Chart(data)
    potential = chart.transform_fold(["Post-reset", "Before reset"], as_=["Trace", "Potential"])
    traces = output_traces(
        potential, y=alt.Y("Potential:Q", title="Membrane potential"), series="Trace", value="Potential",
        tooltip=["Timestep:Q", "Trace:N", "Potential:Q"],
    )
    firing = chart.transform_filter(alt.datum.Spike == 1).mark_point(
        shape="diamond", size=115, filled=True, color=OUTPUT_HIGH,
    ).encode(
        x=x, y=alt.Y("Before reset:Q", title="Membrane potential"), tooltip=["Timestep", "Before reset", "Post-reset"],
    )
    reference = alt.Chart(pd.DataFrame({"Threshold": [threshold]})).mark_rule(
        strokeDash=[5, 4], color="#9e5260",
    ).encode(y="Threshold:Q", tooltip=["Threshold"])
    st.altair_chart(traces + reference + firing)
    st.caption(f"The horizontal guide marks the firing threshold ({threshold:g}). Diamonds mark spikes and their immediate resets.")


def show_attention(result):
    first, second, third = st.columns(3)
    layer = first.selectbox("Encoder layer", tuple(result["attention"]), key="snn_attn_layer")
    history = result["attention"][layer]
    head = second.selectbox("Head", range(history.shape[1]), format_func=lambda index: str(index + 1), key="snn_attn_head")
    mode = third.selectbox("Aggregation", ("Instantaneous", "Cumulative", "Average"), key="snn_attn_mode")
    step = st.slider("Attention timestep", 1, len(history), len(history), key=f"snn_attn_time_{len(history)}") if len(history) > 1 else 1
    maximum = result["spikes"][f"{layer} / Q"].shape[-1] // history.shape[1]
    if mode == "Instantaneous":
        matrix = history[step - 1, head]
    elif mode == "Cumulative":
        matrix = history[:step, head].sum(dim=0)
        maximum *= len(history)
    else:
        matrix = history[:step, head].mean(dim=0)
    sparsity = 1 - int(matrix.count_nonzero()) / matrix.numel()
    st.caption(
        f"Q–K co-activation counts · {sparsity:.1%} zero cells. "
        "Each cell tracks shared active query and key features."
    )
    if mode != "Instantaneous":
        st.caption(f"Includes simulation steps 1 through {step}.")
    labels = result["token_labels"]
    draw_heatmap(
        matrix, labels, labels, "Key token", "Query token",
        domain=[0, maximum], value_title="Co-activations",
    )


def show_activity(result):
    activity = result["stage_activity"]
    per_step = result["spikes_per_timestep"]
    total = int(per_step.sum())
    opportunities = sum(stats["opportunities"] for name, stats in activity.items() if name != "Final representation")
    first, second, third = st.columns(3)
    first.metric("Overall sparsity", f"{1 - total / opportunities:.1%}")
    second.metric("Total spikes", f"{total:,}")
    third.metric("Parameters", f"{result['parameter_count']:,}")
    rows = []
    for name, stats in activity.items():
        rate = stats["spikes"] / stats["opportunities"]
        rows.append((name, stats["spikes"], f"{rate:.1%}", f"{1 - rate:.1%}"))
    stage_outputs = pd.DataFrame(rows, columns=["Stage", "Spikes", "Firing rate", "Sparsity"])
    st.dataframe(
        stage_outputs.style.set_properties(subset=stage_outputs.columns[1:], color=OUTPUT_HIGH), hide_index=True,
    )
    data = pd.DataFrame({
        "Timestep": range(1, len(per_step) + 1),
        "Step spikes": per_step.tolist(),
        "Cumulative spikes": per_step.cumsum(dim=0).tolist(),
    })
    spikes_over_time = alt.Chart(data).transform_fold(["Step spikes", "Cumulative spikes"], as_=["Measure", "Spikes"])
    st.altair_chart(output_traces(
        spikes_over_time, y="Spikes:Q", series="Measure", value="Spikes",
        tooltip=["Timestep:Q", "Measure:N", "Spikes:Q"],
    ))
    st.caption("Totals count the final block output once. CPU timing includes telemetry collection and uses dense PyTorch operations.")


def show_temporal_prediction(result):
    rows = [
        (step, label.capitalize(), float(probability))
        for step, values in enumerate(result["temporal_probabilities"], 1)
        for label, probability in zip(result["class_labels"], values)
    ]
    chart = alt.Chart(pd.DataFrame(rows, columns=["Timestep", "Sentiment", "Probability"]))
    st.altair_chart(output_traces(
        chart, y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        series="Sentiment", value="Probability", domain=[0, 1],
        tooltip=["Timestep", "Sentiment", alt.Tooltip("Probability:Q", format=".1%")],
    ))
    st.caption("At each step the classifier reads the mean activity accumulated so far. The last point is the final prediction.")
