
"""Introduction: what the domain is, why it matters, and how to use this page."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from streamlit_app import inference
from streamlit_app.metrics import checkpoint_validation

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

VARIANTS = (
    (
        "FP32", "The baseline sentiment transformer with full-precision weights.",
        (("Linear weight precision", "32-bit floating point"), ("Trainable parameters", "419,650")),
    ),
    (
        "INT8", "The FP32 transformer with linear weights rounded to integers after training.",
        (("Linear weight precision", "8-bit integer"), ("Quantization method", "Post-training dynamic")),
    ),
    (
        "BNN", "Fine-tunes FP32 with −1 or +1 linear weights and keeps activations in FP32.",
        (("Linear weight precision", "1 bit per binary weight"), ("Binary linear layers", "7")),
    ),
    (
        "SNN", "Neurons accumulate input and communicate through on/off spikes over time.",
        (("Spike encoding", "1 bit per spike"), ("Trained timesteps", "4")),
    ),
)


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


def show_variants():
    st.subheader("What you can explore")
    st.write(
        "FP32 and INT8 share the same trained transformer. "
        "Compare them to see what changes when its linear weights use fewer bits."
    )

    cards = []
    for name, description, model_specs in VARIANTS:
        checkpoint = inference.CHECKPOINT_DIRECTORY / f"{name.lower()}.pt"
        accuracy = checkpoint_validation(checkpoint, {})["validation_accuracy"]
        accuracy_display = f"{accuracy:.2%}" if accuracy is not None else "Unavailable"
        stats = (("Validation accuracy", accuracy_display), *model_specs)
        stats_html = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in stats)
        cards.append(
            f"""
            <article class="explorer-model-card">
                <h4>{name}</h4>
                <p>{description}</p>
                <dl>{stats_html}</dl>
            </article>
            """
        )
    st.html(f'<div class="explorer-model-grid">{"".join(cards)}</div>')
    st.caption("Validation accuracy uses the shared SST-2 holdout and each checkpoint’s trained settings.")


def show_getting_started():
    st.subheader("Before you start")
    st.markdown(
        "- **Use the same sentence for every variant.** This keeps the input fixed when comparing "
        "models with different architectures or precision.\n"
        "- **Keep it short.** The model reads at most 32 tokens. Anything longer is cut off.\n"
        "- **Expect mistakes.** This is a deliberately small model (about 80% accuracy). Where it fails "
        "is part of what you'll investigate.\n"
        "- **Follow the levels in order.** Each one builds on the last, from learning the ideas "
        "to building and judging your own variant."
    )
    st.markdown(
        "| Level | Bloom's skills | What you'll do |\n"
        "|---|---|---|\n"
        "| Beginner | Remember, Understand | Learn the core ideas: attention, quantization, binarization, spiking |\n"
        "| Intermediate | Apply, Analyze | Run sentences through the variants and compare what happens inside |\n"
        "| Advanced | Evaluate, Create | Design your own variant, test it and justify your choices |"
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
