

"""Compare the shipped models against a deployment budget."""

from dataclasses import dataclass
from math import ceil, floor, log10

import streamlit as st

from data.preprocessing import MAX_LENGTH
from streamlit_app import inference
from streamlit_app.model_cards import MODEL_CARDS, model_card_markup, parameter_specs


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
