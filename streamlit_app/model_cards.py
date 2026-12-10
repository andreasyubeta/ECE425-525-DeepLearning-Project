"""Shared model cards for the introduction and architecture recommender."""

from html import escape

from data.preprocessing import MAX_LENGTH
from streamlit_app.metrics import format_memory


MODEL_CARDS = {
    "FP32": (
        "The full-precision sentiment transformer fine-tuned for three epochs.",
        (("Weight precision", "FP32 (32-bit)"),),
    ),
    "INT8": (
        "Fine-tunes from the original FP32 checkpoint with 8-bit token embeddings. All seven linear layers "
        "use dynamic INT8 at inference.",
        (("Weight precision", "INT8 (8-bit)"),),
    ),
    "BNN": (
        "Fine-tunes from the original FP32 checkpoint with −1 or +1 weights in the token embedding "
        "table and all seven linear layers. Activations use FP32.",
        (("Weight precision", "Binary (1-bit)"),),
    ),
    "SNN": (
        "Neurons accumulate input and communicate through on/off spikes over time.",
        (("Spike encoding", "1 bit per spike"), ("Trained timesteps", "4")),
    ),
}


def parameter_specs(metrics):
    if metrics is None:
        memory = count = bit_operations = "Unavailable"
    else:
        memory = format_memory(metrics["deployment_bytes"])
        count = f"{metrics['parameter_count']:,}"
        bit_operations = f"{metrics['forward_bit_operations']:,}"
    return (
        ("Total parameter memory (est.)", memory),
        ("Parameter count", count),
        (f"Bit operations per forward pass ({MAX_LENGTH} tokens, est.)", bit_operations),
    )


def model_card_markup(name, accuracy, extra_specs=()):
    description, model_specs = MODEL_CARDS[name]
    accuracy_display = f"{accuracy:.2%}" if accuracy is not None else "Unavailable"
    stats = (("Validation accuracy", accuracy_display), *model_specs, *extra_specs)
    stats_html = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in stats
    )
    return f"""
        <article class="explorer-model-card">
            <h4>{escape(name)}</h4>
            <p>{escape(description)}</p>
            <dl>{stats_html}</dl>
        </article>
    """
