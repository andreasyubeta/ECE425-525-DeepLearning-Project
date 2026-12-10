"""Show computational measurements for the current inference passes."""

from html import escape

import streamlit as st

from streamlit_app.metrics import format_memory

DIGITS = "0123456789"
SCRAMBLE_MAPS = tuple(str.maketrans(DIGITS, DIGITS[shift:] + DIGITS[:shift]) for shift in (7, 3, 8, 4))


def metric_markup(label, value):
    """Keep the final value accessible while the decorative digits resolve."""
    number_length = len(value.partition(" ")[0])
    attributes = []
    for index, translation in enumerate(SCRAMBLE_MAPS):
        prefix_length = number_length * index // len(SCRAMBLE_MAPS)
        frame = value[:prefix_length] + value[prefix_length:].translate(translation)
        attributes.append(f'data-frame-{index}="{escape(frame)}"')

    return f"""
        <div>
            <dt>{escape(label)}</dt>
            <dd>
                <span class="explorer-run-value">{escape(value)}</span>
                <span class="explorer-run-scramble" aria-hidden="true" {' '.join(attributes)}></span>
            </dd>
        </div>
    """


def run_metrics(result):
    metrics = result["evaluation"]
    values = [
        ("CPU forward time", f"{result['latency_ms']:.2f} ms"),
        ("Forward bit operations (est.)", f"{metrics['forward_bit_operations']:,}"),
        ("Input tokens", f"{metrics['tokens']:,}"),
        ("Parameter memory (est.)", format_memory(metrics["deployment_bytes"])),
        ("Token embedding memory", format_memory(metrics["token_embedding_bytes"])),
    ]
    if metrics["timesteps"] is not None:
        values.extend([
            ("Simulation timesteps", f"{metrics['timesteps']:,}"),
            ("Total spikes", f"{int(result['spikes_per_timestep'].sum()):,}"),
        ])
    return values


def show_run_cards(model_names, results, submitted_models, errors):
    with st.container(key="run-metrics"):
        st.subheader("Computation for this run", anchor=False)
        with st.container(key="run-metrics-grid"):
            for name in model_names:
                result = results.get(name)
                if result is not None:
                    metrics = "".join(metric_markup(label, value) for label, value in run_metrics(result))
                    # Only this model's next forward changes the HTML and restarts its animations.
                    st.html(
                        f'<article class="explorer-run-card" data-pass-id="{result["forward_started_ns"]}">'
                        f"<h4>{name}</h4><dl>{metrics}</dl></article>"
                    )
                else:
                    if name in errors:
                        status = "Inference failed for this variant."
                    elif name in submitted_models:
                        status = "This variant is unavailable."
                    else:
                        status = "Skipped for this run."
                    st.html(f'<article class="explorer-run-card"><h4>{name}</h4><p>{status}</p></article>')
        if results:
            st.caption(
                "CPU time measures the forward pass with intermediate capture. "
                "Bit operations and parameter memory are estimates."
            )
