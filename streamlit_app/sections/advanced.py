"""Evaluate and Create: change the models, test the results, and choose a model for deployment."""

import copy
import json
from dataclasses import dataclass
from math import ceil, floor, log10
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

from data.preprocessing import MAX_LENGTH
from streamlit_app import inference
from streamlit_app.inference import SUPPORTED_MODELS, load_model, run_snn_inference
from streamlit_app.model_cards import MODEL_CARDS, model_card_markup, parameter_specs
from streamlit_app.snn_views import LOAD_ERRORS, snn_controls

# ---------- Create: compress the transformer and tune the spiking neurons ----------

TEST_PATH = Path(__file__).resolve().parents[1] / "assets" / "sst2_test.json"
SPIKE_SAMPLE = 100   # sentences used to measure spikes and CPU time (accuracy uses the full test set)

# Bits used to store one weight at each precision
PRECISIONS = {"FP32": 32, "INT8": 8, "INT4": 4, "Binary": 1}

LAYERS = (
    "Token embedding", "Query (Q)", "Key (K)", "Value (V)",
    "Attention output", "Feed-forward 1", "Feed-forward 2", "Classifier",
)

# The team's trained variants described in the same terms, for comparison
QUESTIONS = (
    "- Which layer hurt accuracy the most when you lowered its precision? Which saved the most memory? "
    "Are they the same layer?\n"
    "- Binarize every layer, then compare your point with the team's BNN. Why is the trained BNN so much better?\n"
    "- What is the fewest SNN timesteps that keeps accuracy close to the trained setting? What does it save?\n"
    "- Raise the firing threshold. What happens to the number of spikes, and to accuracy?\n"
    "- If this model had to run on a small battery-powered chip, which design from your tries would you pick, and why?"
)


@st.cache_data
def load_test_set():
    """The 872 labeled SST-2 test sentences saved by data/make_intro_sample.py."""
    return json.loads(TEST_PATH.read_text(encoding="utf-8"))


def accuracy(predictions, labels):
    """Fraction of predictions that match the correct labels."""
    return sum(p == y for p, y in zip(predictions, labels)) / len(labels)


def predict(model, vocabulary, sentences):
    """Predicted label (0 = negative, 1 = positive) for every sentence, in one batch."""
    with torch.inference_mode():
        logits = model(vocabulary.batch_encode(sentences))
    return logits.argmax(dim=-1).tolist()


@st.cache_data(show_spinner="Scoring the team's trained variants on the test set...")
def preset_predictions():
    """Test-set predictions from the team's trained checkpoints (SNN at its trained settings)."""
    sentences = [row["sentence"] for row in load_test_set()]
    predictions = {}
    for name in SUPPORTED_MODELS:
        try:
            loaded = load_model(name)
            predictions[name] = predict(loaded.model, loaded.vocabulary, sentences)
        except LOAD_ERRORS:
            continue
    return predictions


# ---------- Part 1: compress the transformer ----------

def layer_weights(model):
    """The weight tensor behind each layer the user can change.

    PyTorch stores Q, K and V stacked in one matrix (in_proj_weight), so chunk() splits it
    into three views. Writing into a view changes the real model.
    """
    attention = model.encoder.self_attn
    query, key, value = attention.in_proj_weight.data.chunk(3, dim=0)
    return {
        "Token embedding": model.token_embedding.weight.data,
        "Query (Q)": query,
        "Key (K)": key,
        "Value (V)": value,
        "Attention output": attention.out_proj.weight.data,
        "Feed-forward 1": model.encoder.linear1.weight.data,
        "Feed-forward 2": model.encoder.linear2.weight.data,
        "Classifier": model.classifier.weight.data,
    }


def compress(weight, precision):
    """Round a weight tensor to fewer bits, then store the rounded values back as FP32."""
    if precision == "FP32":
        return weight
    if precision == "Binary":
        # Keep only the sign, scaled by the average size so outputs stay in a sensible range
        return torch.where(weight >= 0, 1.0, -1.0) * weight.abs().mean()
    max_level = 2 ** (PRECISIONS[precision] - 1) - 1    # 127 for INT8, 7 for INT4
    scale = weight.abs().max() / max_level
    return torch.round(weight / scale) * scale


def build_variant(choices):
    """Copy the trained FP32 model and compress each layer to the chosen precision."""
    model = copy.deepcopy(load_model("FP32").model)
    with torch.no_grad():
        for layer, weight in layer_weights(model).items():
            weight.copy_(compress(weight, choices[layer]))
    return model.eval()


def model_size_kb(choices):
    """Storage for all parameters when each chosen layer uses fewer bits."""
    model = load_model("FP32").model
    total_bits = sum(parameter.numel() * 32 for parameter in model.parameters())
    for layer, weight in layer_weights(model).items():
        total_bits -= weight.numel() * (32 - PRECISIONS[choices[layer]])
    return total_bits / 8 / 1024


def describe(choices):
    """Short label for a design, listing only the layers that were changed."""
    changed = [f"{layer} {precision}" for layer, precision in choices.items() if precision != "FP32"]
    return ", ".join(changed) if changed else "All FP32"


def show_compression():
    st.subheader("Create 1: compress the transformer")
    st.write(
        "Start from the trained FP32 model and choose how many bits each layer keeps. "
        "The help icon on each slider shows how many weights that layer holds."
    )
    model = load_model("FP32").model
    counts = {layer: weight.numel() for layer, weight in layer_weights(model).items()}
    total = sum(counts.values())

    with st.form("compression_designer"):
        choices = {}
        left, right = st.columns(2)
        for index, layer in enumerate(LAYERS):
            column = left if index < len(LAYERS) / 2 else right
            choices[layer] = column.select_slider(
                layer, options=list(PRECISIONS), value="FP32", key=f"precision_{index}",
                help=f"{counts[layer]:,} weights ({counts[layer] / total:.1%} of the changeable weights)",
            )
        submitted = st.form_submit_button("Build and evaluate this variant")

    test_set = load_test_set()
    labels = [row["label"] for row in test_set]
    presets = preset_predictions()

    if submitted:
        with st.spinner("Building your variant and scoring the test sentences..."):
            vocabulary = load_model("FP32").vocabulary
            predictions = predict(build_variant(choices), vocabulary, [row["sentence"] for row in test_set])
        st.session_state["compression_result"] = {"choices": dict(choices), "predictions": predictions}
        st.session_state.setdefault("compression_history", []).append({
            "Design": describe(choices),
            "Accuracy": accuracy(predictions, labels),
            "Size (KB)": model_size_kb(choices),
        })

    result = st.session_state.get("compression_result")
    if result is None:
        return

    fp32 = presets["FP32"]
    my_accuracy = accuracy(result["predictions"], labels)
    my_size = model_size_kb(result["choices"])
    columns = st.columns(3)
    columns[0].metric("Test accuracy", f"{my_accuracy:.1%}",
                      delta=f"{(my_accuracy - accuracy(fp32, labels)) * 100:+.1f} pts vs FP32")
    columns[1].metric("Model size", f"{my_size:,.0f} KB",
                      delta=f"{my_size / model_size_kb({layer: 'FP32' for layer in LAYERS}):.0%} of FP32", delta_color="off")
    columns[2].metric("Agrees with FP32",
                      f"{sum(a == b for a, b in zip(result['predictions'], fp32)) / len(labels):.1%}")

    rows = [dict(row, Source="Your tries") for row in st.session_state["compression_history"]]
    for name in ("FP32", "INT8", "BNN"):
        if name in presets:
            rows.append({"Design": f"Team {name}", "Accuracy": accuracy(presets[name], labels),
                         "Size (KB)": load_model(name).evaluation["deployment_bytes"] / 1024,
                         "Source": "Team's trained models"})
    data = pd.DataFrame(rows)
    points = alt.Chart(data).mark_circle(size=160).encode(
        x=alt.X("Size (KB):Q", scale=alt.Scale(zero=False)),
        y=alt.Y("Accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        color=alt.Color("Source:N", title=None),
        tooltip=["Design", alt.Tooltip("Accuracy:Q", format=".1%"), alt.Tooltip("Size (KB):Q", format=",.0f")],
    )
    st.altair_chart(points)
    st.caption("Every design you evaluate is added to this chart. Up and to the left is better: "
               "higher accuracy, smaller model.")

    flipped = [
        {"Sentence": row["sentence"], "Correct": "positive" if row["label"] else "negative",
         "FP32 said": "positive" if before else "negative",
         "Your variant said": "positive" if after else "negative"}
        for row, before, after in zip(test_set, fp32, result["predictions"])
        if before != after
    ]
    with st.expander(f"Sentences where your latest variant disagrees with FP32 ({len(flipped)})"):
        if flipped:
            st.dataframe(pd.DataFrame(flipped), hide_index=True)
        else:
            st.write("None. This variant makes exactly the same decisions as FP32.")

    st.caption(
        "Rounding here is simulated: weights are rounded to the chosen precision but stored back as 32-bit "
        "numbers, so the accuracy is real while the size is what the rounded weights would need. Nothing is "
        "retrained, unlike the team's BNN, which was fine-tuned after binarizing."
    )


# ---------- Part 2: tune the spiking neurons ----------

def evaluate_snn(loaded, settings, test_set):
    """Accuracy on the full test set, plus spikes and CPU time measured on a sample of sentences."""
    model = copy.deepcopy(loaded.model)
    model.configure_neurons(settings)
    model.eval()
    sentences = [row["sentence"] for row in test_set]
    predictions = predict(model, loaded.vocabulary, sentences)

    spikes, opportunities, latency = 0, 0, 0.0
    sample = sentences[:SPIKE_SAMPLE]
    for sentence in sample:
        result = run_snn_inference(loaded, sentence, settings)
        for name, stats in result["stage_activity"].items():
            if name != "Final representation":
                spikes += stats["spikes"]
                opportunities += stats["opportunities"]
        latency += result["latency_ms"]

    return {
        "predictions": predictions,
        "spikes": spikes / len(sample),
        "firing_rate": spikes / opportunities,
        "latency_ms": latency / len(sample),
    }


def describe_settings(settings):
    return f"T={settings.timesteps}, θ={settings.threshold:g}, β={settings.beta:g}"


def show_spiking():
    st.subheader("Create 2: tune the spiking neurons")
    st.write(
        "Change how the SNN's neurons behave. Timesteps set how long each neuron integrates, the threshold "
        "sets how much charge a spike needs, and β sets how slowly charge leaks away."
    )
    selection = snn_controls()
    if selection is None:
        return

    test_set = load_test_set()
    labels = [row["label"] for row in test_set]
    if st.button("Evaluate these SNN settings", key="evaluate_snn"):
        with st.spinner("Scoring the test set and counting spikes..."):
            outcome = evaluate_snn(selection.loaded, selection.settings, test_set)
            if "snn_trained_result" not in st.session_state:
                trained = selection.loaded.model.config.neurons
                st.session_state["snn_trained_result"] = evaluate_snn(selection.loaded, trained, test_set)
        st.session_state["snn_result"] = dict(outcome, label=describe_settings(selection.settings))
        st.session_state.setdefault("snn_history", []).append({
            "Settings": describe_settings(selection.settings),
            "Accuracy": accuracy(outcome["predictions"], labels),
            "Spikes per sentence": outcome["spikes"],
            "CPU ms per sentence": outcome["latency_ms"],
        })

    result = st.session_state.get("snn_result")
    if result is None:
        return
    trained = st.session_state["snn_trained_result"]

    my_accuracy = accuracy(result["predictions"], labels)
    trained_accuracy = accuracy(trained["predictions"], labels)
    columns = st.columns(4)
    columns[0].metric("Test accuracy", f"{my_accuracy:.1%}",
                      delta=f"{(my_accuracy - trained_accuracy) * 100:+.1f} pts vs trained")
    columns[1].metric("Spikes per sentence", f"{result['spikes']:,.0f}",
                      delta=f"{result['spikes'] / max(trained['spikes'], 1):.0%} of trained", delta_color="off")
    columns[2].metric("Firing rate", f"{result['firing_rate']:.1%}")
    columns[3].metric("CPU time per sentence", f"{result['latency_ms']:.1f} ms")

    history = pd.DataFrame(st.session_state["snn_history"])
    points = alt.Chart(history).mark_circle(size=160).encode(
        x=alt.X("Spikes per sentence:Q"),
        y=alt.Y("Accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        tooltip=["Settings", alt.Tooltip("Accuracy:Q", format=".1%"),
                 alt.Tooltip("Spikes per sentence:Q", format=",.0f"), alt.Tooltip("CPU ms per sentence:Q", format=".1f")],
    )
    trained_line = alt.Chart(pd.DataFrame({"Accuracy": [trained_accuracy]})).mark_rule(
        strokeDash=[5, 4], color="gray").encode(y="Accuracy:Q")
    st.altair_chart(points + trained_line)
    st.caption(
        "Each dot is one setting you evaluated; the dashed line is the trained setting's accuracy. Spikes are "
        "the SNN's energy cost on neuromorphic hardware, so up and to the left is better. Spikes and CPU time "
        f"are measured on the first {SPIKE_SAMPLE} test sentences; accuracy uses all of them."
    )

    st.markdown("**Try one sentence with these settings**")
    sentence = st.text_input("Sentence", value="I loved the movie", key="snn_try_sentence")
    if sentence.strip():
        trained_settings = selection.loaded.model.config.neurons
        left, right = st.columns(2)
        for column, title, settings in ((left, "Trained settings", trained_settings),
                                        (right, "Your settings", selection.settings)):
            outcome = run_snn_inference(selection.loaded, sentence, settings)
            column.metric(title, outcome["class_labels"][outcome["prediction"]].capitalize(),
                          delta=f"{outcome['confidence']:.1%} confident, "
                                f"{int(outcome['spikes_per_timestep'].sum()):,} spikes",
                          delta_color="off")


# ---------- Evaluate: recommend a model for a deployment budget ----------

RECOMMENDATION_METHODS = (
    "Highest validation accuracy",
    "Balanced",
    "Smallest parameter memory",
    "Lowest estimated energy",
    "Highest estimated throughput",
)


@dataclass(frozen=True)
class ResourceBudget:
    memory_kib: float
    energy_uj: float
    throughput: float


@dataclass(frozen=True)
class ModelEstimate:
    name: str
    metrics: dict
    energy_uj: float
    throughput: float

    @property
    def memory_kib(self):
        return self.metrics["deployment_bytes"] / 1024

    @property
    def accuracy(self):
        return self.metrics["validation_accuracy"]

    def unmet_limits(self, budget):
        return [
            label for label, exceeded in (
                ("memory", self.memory_kib > budget.memory_kib),
                ("energy", self.energy_uj > budget.energy_uj),
                ("throughput", self.throughput < budget.throughput),
            )
            if exceeded
        ]


def rank_matching_models(candidates, budget, method):
    """Rank candidates that meet every resource limit, with stable tie breaks."""
    def balanced_score(candidate):
        return (
            candidate.accuracy
            + (1 - candidate.memory_kib / budget.memory_kib)
            + (1 - candidate.energy_uj / budget.energy_uj)
            + (1 - budget.throughput / candidate.throughput)
        ) / 4

    priority = {
        "Highest validation accuracy": lambda candidate: -candidate.accuracy,
        "Balanced": lambda candidate: -balanced_score(candidate),
        "Smallest parameter memory": lambda candidate: candidate.memory_kib,
        "Lowest estimated energy": lambda candidate: candidate.energy_uj,
        "Highest estimated throughput": lambda candidate: -candidate.throughput,
    }[method]
    eligible = (candidate for candidate in candidates if not candidate.unmet_limits(budget))
    return sorted(
        eligible,
        key=lambda candidate: (priority(candidate), -candidate.accuracy, candidate.memory_kib, candidate.name),
    )


def collect_estimates(model_names, energy_pj, capacity_gops):
    candidates, unavailable = [], []
    for name in model_names:
        try:
            metrics = inference.load_model(name).metrics_for(name, MAX_LENGTH)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            unavailable.append(name)
            continue
        if metrics["validation_accuracy"] is None:
            unavailable.append(name)
            continue
        bit_operations = metrics["forward_bit_operations"]
        candidates.append(ModelEstimate(
            name, metrics,
            energy_uj=bit_operations * energy_pj / 1_000_000,
            throughput=capacity_gops * 1_000_000_000 / bit_operations,
        ))
    return candidates, unavailable


def show_hardware_assumptions():
    with st.expander("Hardware assumptions and ranking"):
        capacity_col, energy_col = st.columns(2)
        capacity_gops = capacity_col.number_input(
            "Compute capacity (Gbit-ops/s)", min_value=0.01, value=25.0, step=1.0,
            key="recommender_capacity",
        )
        energy_pj = energy_col.number_input(
            "Energy per modeled bit operation (pJ)", min_value=0.001, value=1.0, step=0.1,
            format="%.3f", key="recommender_energy_per_op",
        )
        st.markdown(
            f"- For a {MAX_LENGTH}-token input, compute energy is bit operations × energy per bit operation. "
            "Throughput is compute capacity ÷ bit operations per inference. These projections describe "
            "compute. Data movement, runtime overhead, and actual hardware utilization are separate.\n"
            "- The memory budget applies to parameter storage. BNN assumes packed linear weights. "
            "Working memory and tokenizer storage require separate budgets. SNN uses its trained timestep count.\n"
            "- Each method ranks models that meet all three limits. **Balanced** gives equal weight to "
            "validation accuracy, unused memory fraction, unused energy fraction, and throughput headroom "
            "(1 − required throughput ÷ estimated throughput). Ties favor higher accuracy, then smaller storage."
        )
    return energy_pj, capacity_gops


def resource_slider(column, label, maximum_estimate, key, *, default=None):
    """Round the upper bound while retaining the user's requested budget."""
    magnitude = floor(log10(maximum_estimate))
    rounding_order = max(1, magnitude - 1) if magnitude >= 1 else magnitude
    increment = 10.0**rounding_order
    upper = round(ceil(maximum_estimate / increment) * increment, max(0, -rounding_order))
    step_order = min(0, magnitude - 1)
    preferred_key = f"{key}_preferred"

    def remember_budget():
        st.session_state[preferred_key] = st.session_state[key]

    preferred = st.session_state.get(preferred_key, upper if default is None else default)
    return column.slider(
        label, min_value=0.0, max_value=upper, value=min(preferred, upper),
        step=10.0**step_order, format=f"%.{-step_order}f", key=key, on_change=remember_budget,
    )


def show_recommendations(candidates, budget, method):
    matches = rank_matching_models(candidates, budget, method)
    if not matches:
        st.warning("No selected model meets all three limits.")
    else:
        cards = []
        for candidate in matches:
            specs = (
                *parameter_specs(candidate.metrics),
                ("Compute energy per inference (est.)", f"{candidate.energy_uj:,.1f} µJ"),
                ("Throughput (est.)", f"{candidate.throughput:,.1f} inferences/s"),
            )
            cards.append(model_card_markup(candidate.name, candidate.accuracy, specs))
        st.success(f"{len(matches)} of {len(candidates)} evaluated models fit within your limits.")
        st.html(f'<div class="explorer-matching-models">{"".join(cards)}</div>')

    rows = []
    for candidate in candidates:
        unmet = candidate.unmet_limits(budget)
        rows.append({
            "Candidate": candidate.name,
            "Validation accuracy (%)": round(candidate.accuracy * 100, 2),
            "Parameter memory (KiB, est.)": round(candidate.memory_kib, 1),
            "Compute energy (µJ/inference, est.)": round(candidate.energy_uj, 1),
            "Throughput (inferences/s, est.)": round(candidate.throughput, 1),
            "Budget fit": f"Outside limits ({', '.join(unmet)})" if unmet else "Fits",
        })
    st.dataframe(rows, hide_index=True)


def show_recommender():
    with st.container(border=True, key="lesson-card-recommender"):
        st.subheader("Model architecture recommender", anchor=False)
        models_col, method_col = st.columns(2)
        model_names = models_col.multiselect(
            "Candidate models", options=list(MODEL_CARDS), default=list(MODEL_CARDS), key="recommender_models",
        )
        method = method_col.selectbox("Recommendation method", RECOMMENDATION_METHODS, key="recommender_method")

        st.caption("Energy and throughput use editable hardware assumptions. The defaults are illustrative.")
        energy_pj, capacity_gops = show_hardware_assumptions()
        if not model_names:
            st.info("Select at least one candidate model to get a recommendation.")
            return
        candidates, unavailable = collect_estimates(model_names, energy_pj, capacity_gops)
        if unavailable:
            st.warning(f"Model metrics are unavailable for {', '.join(unavailable)}.")
        if not candidates:
            return

        memory_col, energy_col, throughput_col = st.columns(3)
        budget = ResourceBudget(
            memory_kib=resource_slider(
                memory_col, "Parameter memory budget (KiB)",
                max(candidate.memory_kib for candidate in candidates), "recommender_memory",
            ),
            energy_uj=resource_slider(
                energy_col, "Energy budget per inference (µJ)",
                max(candidate.energy_uj for candidate in candidates), "recommender_energy",
            ),
            throughput=resource_slider(
                throughput_col, "Minimum throughput (inferences/s)",
                max(candidate.throughput for candidate in candidates), "recommender_throughput", default=10.0,
            ),
        )
        show_recommendations(candidates, budget, method)


def render():
    st.header("Evaluate and Create", anchor="advanced")
    st.write(
        "Up to now you have explored the models as they were trained. Here you change them: compress the "
        "transformer's layers and retune the spiking neurons, test each design on the 872 SST-2 test "
        "sentences, then weigh the trained models against a deployment budget."
    )
    if TEST_PATH.exists():
        with st.container(border=True, key="lesson-card-compression"):
            show_compression()
        with st.container(border=True, key="lesson-card-snn-tuning"):
            show_spiking()
    else:
        st.warning("Test set missing. Run `python -m data.make_intro_sample` from the project root.")

    show_recommender()

    with st.container(border=True, key="lesson-card-deployment-takeaway"):
        st.subheader("Choosing a model for deployment", anchor=False)
        st.markdown(
            "The right architecture depends on what your application needs and what the target device "
            "runs efficiently. Available kernels, memory limits, and the shape of your workload determine "
            "whether lower precision or sparse spikes offer a practical benefit.\n\n"
            "Use this app’s experiments to shortlist candidates. The observed accuracy reflects these "
            "checkpoints, training setups, and data splits. The energy and throughput estimates also "
            "depend on the hardware assumptions you entered.\n\n"
            "Models with similar overall accuracy can get different examples right. One sentiment model "
            "might handle negation better while another works better on informal language. Decide which "
            "advantages matter by considering how often those cases occur and what a wrong prediction costs.\n\n"
            "Before deploying, define acceptable error rates on representative held-out data, including "
            "the cases that matter most to your application. Benchmark candidates on the target device "
            "with realistic input lengths and batch sizes. Measure peak memory, latency, throughput, "
            "and energy per inference where possible. Keep a reference checkpoint and record your "
            "settings so you can repeat the comparison later."
        )

    with st.container(border=True, key="lesson-card-questions"):
        st.subheader("Questions to consider", anchor=False)
        st.markdown(QUESTIONS)
