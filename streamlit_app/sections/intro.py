
"""Introduction: what the domain is, why it matters, and how to use this page."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

OVERVIEW_PATH = Path(__file__).resolve().parents[1] / "assets" / "sst2_overview.json"
LABELS = ("negative", "positive")

PIPELINE = """
digraph {
    rankdir=LR
    node [shape=box, style="rounded,filled", fillcolor="#1e3a5f", color="#1e3a5f",
          fontcolor="white", fontname="Helvetica"]
    edge [color="#888888"]
    sentence [label="'a wonderful movie'"]
    tokens [label="1. Tokens"]
    embeddings [label="2. Embeddings"]
    attention [label="3. Attention"]
    ffn [label="4. Feed-forward"]
    classifier [label="5. Classifier"]
    prediction [label="Positive (97.5%)"]
    sentence -> tokens -> embeddings -> attention -> ffn -> classifier -> prediction
}
"""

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

VARIANTS = pd.DataFrame([
    {"Variant": "FP32", "What it is": "Precision format (baseline)",
     "How it works": "The trained transformer with every number stored as a 32-bit decimal. "
                     "Everything else is compared against it.",
     "Status": "Ready"},
    {"Variant": "INT8", "What it is": "Precision format (quantized)",
     "How it works": "The same trained weights, with the linear layers rounded to 8-bit "
                     "integers after training. No retraining.",
     "Status": "Ready"},
    {"Variant": "BNN", "What it is": "Binarized variant",
     "How it works": "Starts from FP32, then forces the Q, K and V weights to +1 or -1 "
                     "and fine-tunes so the model adapts.",
     "Status": "Ready"},
    {"Variant": "SNN", "What it is": "Spiking variant",
     "How it works": "Neurons pass information as on/off spikes over several timesteps, "
                     "like neurons in the brain.",
     "Status": "Coming soon"},
])


@st.cache_data
def load_overview():
    """Read the saved SST-2 summary once and reuse it on every rerun."""
    return json.loads(OVERVIEW_PATH.read_text(encoding="utf-8"))


def show_pipeline():
    """A 30-second overview of how a sentence becomes a prediction."""
    st.graphviz_chart(PIPELINE)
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


def render():
    st.title("Efficient Transformers Explorer", anchor="introduction")
    st.write(
        "Transformers power modern language AI, but they are expensive to run. This page "
        "explores what happens to one when you make it smaller and cheaper: storing its "
        "numbers with fewer bits, forcing weights to +1 or -1, or letting neurons communicate in spikes."
    )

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

    st.subheader("How the model works in 30 seconds")
    show_pipeline()

    st.subheader("The task: movie-review sentiment")
    show_dataset()

    st.subheader("What you can explore")
    st.info(
        "**FP32 and INT8 are not two different models.** They are the same trained transformer "
        "with its numbers stored at different precision. Comparing them shows exactly what "
        "precision alone changes."
    )
    st.dataframe(VARIANTS, hide_index=True)

    st.subheader("Before you start")
    st.markdown(
        "- **Use the same sentence for every variant.** Only the precision or neuron type changes "
        "between them, so any difference in the output comes from that change and not from the text.\n"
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