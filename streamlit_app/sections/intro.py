
"""Introduction: what the domain is, why it matters, and how to use this page."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from data.preprocessing import MAX_LENGTH
from streamlit_app import inference
from streamlit_app.metrics import checkpoint_validation
from streamlit_app.model_cards import MODEL_CARDS, model_card_markup, parameter_specs

OVERVIEW_PATH = Path(__file__).resolve().parents[1] / "assets" / "sst2_overview.json"
LABELS = ("negative", "positive")

PIPELINE_STEPS = [
    ("Tokens", "The sentence is lowercased and split into words. Each word is swapped for an ID "
               "number from a 6,000-word vocabulary. Unknown words become `<unk>`."),
    ("Embeddings", "Each ID looks up a list of 64 numbers the model learned during training. "
                   "A position embedding is added so the model knows the word order."),
    ("Attention", "Every word scores how relevant every other word is, then blends in their "
                  "information. This is how 'not' can change the meaning of 'bad'."),
    ("Feed-forward", "Each word's vector passes through a small two-layer network on its own, "
                     "refining what the word means in this sentence."),
    ("Classifier", "All the word vectors are averaged into one sentence vector, which is scored "
                   "as positive or negative and turned into probabilities."),
]


@st.cache_data
def load_overview():
    """Read the saved SST-2 summary once and reuse it on every rerun."""
    return json.loads(OVERVIEW_PATH.read_text(encoding="utf-8"))


def show_pipeline():
    """A 30-second overview of how a sentence becomes a prediction."""
    with st.container(key="pipeline-flow"):
        cards = [
            "**Sentence**\n\n“a wonderful movie”",
            *(f"**{name}**" for name, _ in PIPELINE_STEPS),
            "**Prediction**\n\nPositive (97.5%)",
        ]
        for index, content in enumerate(cards):
            with st.container(border=True, key=f"pipeline-card-{index}"):
                st.markdown(content)

    for number, (name, explanation) in enumerate(PIPELINE_STEPS, start=1):
        st.markdown(f"**{number}. {name}:** {explanation}")
    st.caption("The Beginner section explains each step in depth.")


def show_dataset():
    """Split sizes, example sentences, label balance and sentence lengths for SST-2."""
    st.write(
        "Every variant reads a movie-review sentence and decides whether it is **positive** "
        "or **negative**. They all learned from **SST-2** (Stanford Sentiment Treebank), "
        "a standard benchmark of sentences from movie reviews labeled by people."
    )
    if not OVERVIEW_PATH.exists():
        st.warning("Dataset overview missing. Run `python -m data.make_intro_sample` from the project root.")
        return
    overview = load_overview()

    for column, (split, size) in zip(st.columns(3), overview["split_sizes"].items()):
        column.metric(f"{split.capitalize()} sentences", f"{size:,}")

    st.markdown("**Example sentences from the test set**")
    st.dataframe(pd.DataFrame(overview["examples"]), hide_index=True)

    labels_column, lengths_column = st.columns(2)

    with labels_column:
        rows = [
            {"Split": split, "Label": label, "Sentences": count}
            for split, counts in overview["label_counts"].items()
            for label, count in zip(LABELS, counts)
        ]
        chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
            x=alt.X("Split:N", title=None),
            xOffset="Label:N",
            y=alt.Y("Sentences:Q"),
            color=alt.Color("Label:N"),
            tooltip=["Split", "Label", "Sentences"],
        )
        st.altair_chart(chart)
        st.caption("Positive and negative are roughly balanced, so a model can't score well by always guessing one label.")

    with lengths_column:
        rows = [{"Words": int(words), "Sentences": count}
                for words, count in overview["train_word_counts"].items()]
        bars = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
            x=alt.X("Words:Q", bin=alt.Bin(step=2), title="Words per sentence"),
            y=alt.Y("sum(Sentences):Q", title="Sentences"),
        )
        cutoff = alt.Chart(pd.DataFrame({"Words": [32]})).mark_rule(strokeDash=[4, 4]).encode(x="Words:Q")
        st.altair_chart(bars + cutoff)
        st.caption("The dashed line is the 32-token limit. The model reads at most 32 tokens, so longer reviews get cut off.")


def show_purpose():
    st.subheader("What this is about")
    st.markdown(
        "A neural network is a large collection of stored numbers (**weights**) and the arithmetic done with them. "
        "Normally every weight is a 32-bit decimal number. **Model compression** asks how few bits, "
        "and how simple the arithmetic, a model can use before it stops making good decisions. "
        "Here we compare four versions of the same small sentiment transformer."
    )

    why_column, who_column = st.columns(2)
    with why_column:
        st.markdown(
            "#### Why it matters\n"
            "- Smaller models fit on phones, watches and embedded chips\n"
            "- Simpler arithmetic means faster answers and less battery and electricity\n"
            "- Running on the device keeps your data private and works offline"
        )
    with who_column:
        st.markdown(
            "#### Who benefits\n"
            "- Engineers putting AI on edge and embedded hardware\n"
            "- Companies paying to serve millions of predictions a day\n"
            "- Students and researchers learning how models trade accuracy for efficiency"
        )


def conventional_card_metrics(name):
    try:
        return inference.load_model(name).metrics_for(name, MAX_LENGTH)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return None


def show_variants():
    st.subheader("What you can explore")
    st.write(
        "All four models use the same token IDs. Compare how storing token embeddings and "
        "linear weights at different precisions affects model size and predictions."
    )

    cards = []
    for name in MODEL_CARDS:
        if name == "SNN":
            checkpoint = inference.default_checkpoint_path(name)
            accuracy = checkpoint_validation(checkpoint, {})["validation_accuracy"]
            cards.append(model_card_markup(name, accuracy))
        else:
            metrics = conventional_card_metrics(name)
            accuracy = metrics["validation_accuracy"] if metrics is not None else None
            cards.append(model_card_markup(name, accuracy, parameter_specs(metrics)))
    st.html(f'<div class="explorer-model-grid">{"".join(cards)}</div>')
    with st.expander("How model card metrics are calculated"):
        st.markdown(
            "- **Validation accuracy** is correct predictions divided by 6,735 examples in the shared "
            "SST-2 holdout, using each checkpoint’s trained settings. The app reads the count from "
            "`validation_metrics.json` after matching the checkpoint’s SHA-256 hash. When no matching "
            "report entry exists, the app uses any validation accuracy saved in the checkpoint.\n"
            "- **Weight precision** describes inference weights. FP32 uses 32-bit floating-point weights. "
            "INT8 stores token and linear weights at eight bits. BNN uses one sign bit per value in the "
            "token embedding table and the binary linear weight matrices. Position embeddings and normalization "
            "weights use FP32 in all three.\n"
            "- **Total parameter memory (est.)** adds the bytes for stored weights, biases, and the INT8 "
            "token row scales. The BNN estimate counts one bit per binary linear weight, and its PyTorch "
            "checkpoint stores those linear tensors in FP32. The estimate covers parameter storage. "
            "Activation buffers, the tokenizer, and file overhead are separate.\n"
            "- **Parameter count** counts individual learned values, including the token and position "
            "embeddings, linear and normalization weights, and biases. Each conventional model has "
            "384,000 token values, 2,048 positional values, 32,896 linear weights, and 706 bias and "
            "normalization values, for a total of 419,650 parameters.\n"
            f"- **Bit operations per forward pass (est.)** uses a full {MAX_LENGTH}-token input. For each "
            "linear or attention matrix product, the estimate multiplies the number of multiply-accumulates "
            "(MACs) by the cost per MAC. That cost is the product of the two operand bit widths plus the "
            "accumulator bit width. Attention score and value products use FP32 in all three. FP32 "
            "linear layers cost 1,056 bit operations per MAC, INT8 layers cost 96, and BNN binary "
            "linear layers cost 64. The projections, feed-forward layers, and classifier total "
            "1,048,704 MACs, and the two attention products total 131,072 MACs. For INT8, "
            "that gives `1,048,704 × 96 + 131,072 × 1,056 = 239,087,616` bit operations.\n"
            "- **SNN spike encoding and trained timesteps** describe the shipped spiking model. The "
            "1-bit value represents whether a spike occurs at a given timestep. The neuron configuration "
            "in the checkpoint sets the four trained timesteps."
        )


def show_getting_started():
    st.subheader("Before you start")
    st.markdown(
        ":red[1.] **Keep it short.** The model reads at most 32 tokens. Anything longer is cut off.\n\n"
        ":red[2.] **Expect mistakes.** This is a deliberately small model (about 80% accuracy). Where it fails "
        "is part of what you'll investigate.\n\n"
        ":red[3.] **Follow the levels in order.** Each one builds on the last, from learning the ideas "
        "to building and judging your own variant."
    )
    st.markdown(
        "| Level | Bloom's skills | What you'll do |\n"
        "|---|---|---|\n"
        "| Beginner | Remember, Understand | Learn the core ideas: attention, quantization, binarization, spiking |\n"
        "| Intermediate | Apply, Analyze | Run sentences through the variants and compare what happens inside |\n"
        "| Advanced | Evaluate, Create | Choose a model that fits a deployment budget |"
    )


def render():
    st.html(
        """
        <section id="introduction" class="explorer-intro" aria-labelledby="intro-heading">
            <h2 id="intro-heading">Transformers power modern language AI, but they are expensive to run.</h2>
            <h3><a href="#introduction">This page explores what happens to one
                when you make it smaller and cheaper: storing its numbers with fewer bits, forcing
                weights to +1 or -1, or letting neurons communicate in spikes.</a></h3>
        </section>
        """
    )

    with st.container(border=True, key="lesson-card-purpose"):
        show_purpose()
    with st.container(border=True, key="lesson-card-pipeline"):
        st.subheader("How the model works in 30 seconds")
        show_pipeline()
    with st.container(border=True, key="lesson-card-dataset"):
        st.subheader("The task: movie-review sentiment")
        show_dataset()
    with st.container(border=True, key="lesson-card-variants"):
        show_variants()
    with st.container(border=True, key="lesson-card-getting-started"):
        show_getting_started()
