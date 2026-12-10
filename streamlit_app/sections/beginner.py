
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


EXAMPLE_WEIGHTS = np.array([0.82, -0.47, 0.05, -1.10, 0.31, 0.64, -0.22, 0.97, -0.71, 0.13])

QUIZZES = {
    "FP32": (
        (
            "What is a weight?",
            ("A word in the input", "A number the model learns during training", "The final prediction"),
            "A number the model learns during training",
            "The model learns weights that scale its inputs.",
        ),
        (
            "In attention, what do the queries and keys decide?",
            ("How much each word focuses on every other word", "Which label is correct", "How many words the input has"),
            "How much each word focuses on every other word",
            "The model compares each query with every key to calculate attention weights.",
        ),
    ),
    "INT8": (
        (
            "How many different values can an INT8 number take?",
            ("8", "128", "256", "32"),
            "256",
            "Signed INT8 has 256 possible values, from −128 to 127.",
        ),
        (
            "Where does the INT8 model start?",
            ("A random initialization", "The trained FP32 checkpoint", "Two different datasets"),
            "The trained FP32 checkpoint",
            "It starts from the original FP32 checkpoint, fine-tunes with 8-bit token rows, "
            "and packs the linear weights for inference.",
        ),
    ),
    "BNN": (
        (
            "In the BNN, which values can the linear weights take during inference?",
            ("0 or 1", "Any decimal number", "-1 or +1", "-128 to 127"),
            "-1 or +1",
            "The binary linear layers use the sign of each weight.",
        ),
    ),
    "SNN": (
        (
            "When does the neuron in the fixed-reset example fire?",
            ("Every timestep", "Only when its input is negative", "When its membrane potential reaches the threshold"),
            "When its membrane potential reaches the threshold",
            "In this example, the neuron fires when its voltage reaches the threshold and then resets to zero.",
        ),
        (
            "When does a neuron in our model fire, and what happens to its voltage?",
            (
                "It fires above the threshold and resets its voltage to zero.",
                "It fires above the threshold and subtracts the threshold from its voltage.",
                "It fires every timestep and leaves its voltage unchanged.",
            ),
            "It fires above the threshold and subtracts the threshold from its voltage.",
            "Resetting to zero is common in introductory fixed-reset LIF examples. "
            "Our neuron immediately subtracts the threshold value, preserving the excess voltage.",
        ),
    ),
}

def quantize(weights, bits):
    max_level = 2 ** (bits-1) -1
    scale = np.abs(weights).max()/max_level
    levels = np.round(weights / scale)
    return levels * scale, levels, scale

def simulate_lif(input_current, leak, threshold):
    potential = 0.0
    potentials, spikes = [],[]
    for current in input_current:
        potential = leak * potential + current
        fired = potential >=threshold
        potentials.append(potential)
        spikes.append(fired)
        if fired:
            potential = 0.0
    return potentials, spikes

def show_basics():
    st.subheader("1. What a neural network is")
    st.markdown("A neural network is build from **neurons**. Each neuron multiplies its input by learned "
                "nuymbers called **weights**, adds them up with a **bias**, and passes the result onwards.")

    st.latex(r"y = w_1 x_1 + w_2x_2 + \dots + w_n x_n + b")
    st.markdown(
        "- $x_1 \\dots x_n$ : the inputs (words in the form of numbers)\n"
        "- $w_1 \\dots w_n$ : the weights, learned during training\n"
        "- $b$ : the bias, learned offset\n"
        "- $y$ : the output passed onto the next layer\n\n"

        "A **layer** is many neurons side by side, and **training** means nudging every weight so the models predictions get closer to the correct labels. Out model has about 420,000 weights. Every variant on this page changes *how those weights are stored or used*."
    )

def show_transformer():
    st.subheader("2. Looking inside the transformer")
    st.markdown(
        "**Embeddings.** Each word ID looks up a list of 64 learned numbers, its embedding. Words "
        "with similar meanings end up with similar lists.\n\n"
        "**Queries, keys and values.** Three weight matrices turn every word's embedding into three new vectors:\n"
        "- **Query (Q):** what this word is looking for\n"
        "- **Key (K):** what this word offers to others\n"
        "- **Value (V):** the information this word passes along\n\n"
        "**Attention** compares every query with every key to decide how much each word should listen to each other word:"
    )

    st.latex(r"\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{Q K ^\top}{\sqrt{d_k}}\right) V")
    st.markdown(
        "- $QK^\\top$: a score for every pair of words (higher = more relevant)\n"
        "- $\\sqrt{d_k}$: divides by the square root of the vector size (32 per head here) to keep scores in a stable range\n"
        "- softmax: turns each row of scores into percentages that add up to 100%\n"
        "- multiplying by $V$: each word becomes a weighted blend of the information it attended to\n\n"
        "Our model runs **2 attention heads** side by side, each free to focus on different relationships. "
        "After attention, a **feed-forward network** processes each word on its own, and the **classifier** "
        "averages all words into one sentence vector and scores it positive or negative."
    )

    st.caption("Illustration: in 'not a bad movie', the word 'bad' might attend strongly to 'not', which lets the model flip its meaning.")

    st.dataframe(
        pd.DataFrame(
            [[0.70, 0.20, 0.10], [0.55, 0.35, 0.10], [0.15, 0.40, 0.45]],
            index=["not", "bad", "movie"], columns=["not", "bad", "movie"]
        )
    )

def show_quantization():
    st.subheader("3. Number precision and quantization")
    st.markdown(
        "computers store numbers as **bits**. More bits means more possible values," \
        " but more memory and more energy per calculation.\n\n"
        "**FP32 (32-bit floating point)** stores a decimal number in three parts:"
    )

    st.latex(r"\text{value} = (-1)^{s} \times 1.m \times 2^{\,e-127}")
    st.markdown(
        "- $s$: 1 sign bit (positive or negative)\n"
        "- $e$: 8 exponent bits (how big or small, like scientific notation)\n"
        "- $m$: 23 mantissa bits (the precise digits)\n\n"
        "**INT8 (8-bit integer)** can only store whole numbers from -128 to 127, which is 256 values in total. "
        "**Quantization** maps each FP32 weight onto that grid:"
    )

    st.latex(r"q = \text{round}\left(\frac{w}{s}\right), \qquad s = \frac{\max |w|}{127}, \qquad \hat{w} = q \times s")
    st.markdown(
        "- $w$: the original FP32 weight\n"
        "- $s$: the **scale**, the real-world size of one integer step\n"
        "- $q$: the integer actually stored (-127 to 127)\n"
        "- $\\hat{w}$: the value the model computes with; $w - \\hat{w}$ is the **rounding error**\n\n"
        "Our INT8 variant fine-tunes the model with 8-bit token embeddings. "
        "It also packs the seven linear weight tensors to 8 bits for inference. "
        "Try fewer bits below to see the rounding error grow."
    )

    bits = st.select_slider("Bits per weight", options =[2,3,4,8], value = 8, key="beginner_bits")
    rounded, levels, scale = quantize(EXAMPLE_WEIGHTS, bits)

    rows = []
    for index, (original, approx) in enumerate(zip(EXAMPLE_WEIGHTS,rounded), start = 1):
        rows.append({"Weight": f"w{index}", "Version": "Original FP32", "Value": float(original)})
        rows.append({"Weight": f"w{index}", "Version": f"Rounded to {bits} bits", "Value": float(approx)})
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("Weight:N", sort=None, title=None),
        xOffset="Version:N",
        y=alt.Y("Value:Q"),
        color=alt.Color("Version:N", title=None),
        tooltip=["Weight", "Version", alt.Tooltip("Value:Q", format=".4f")],
    )
    st.altair_chart(chart)

    left, middle, right = st.columns(3)
    left.metric("Levels used", f"{2 * int(np.abs(levels).max()) + 1}")
    middle.metric("Step size (scale)", f"{scale:.4f}")
    right.metric("Average rounding error", f"{np.abs(EXAMPLE_WEIGHTS - rounded).mean():.4f}")



def show_binarization():
    st.subheader("4. Binary Neural Networks (BNN)")
    st.markdown("A binary-weight layer uses each weight's **sign** during the forward pass.")

    st.latex(r"w_b = \text{sign}(w) = \begin{cases} +1 & w \ge 0 \\ -1 & w < 0 \end{cases}")
    st.markdown(
        "Multiplying by +1 or -1 needs no multiplier at all: $x \\times (+1) = x$ and $x \\times (-1) = -x$. "
        "A packed deployment kernel can use those signs to choose additions or subtractions. "
        "This app feeds FP32 sign tensors through PyTorch's linear kernel.\n\n"
        "**The training problem:** sign(w) is flat everywhere, so its slope (gradient) is zero and normal "
        "training can't learn. The **straight-through estimator (STE)** gets around this. The forward pass "
        "uses $w_b$, but the backward pass pretends the sign function wasn't there, as long as the weight is between -1 and 1:"
    )

    st.latex(r"\frac{\partial L}{\partial w} \approx \frac{\partial L}{\partial w_b} \cdot \mathbf{1}_{|w| \le 1}")
    st.markdown(
        "- $L$: the loss (how wrong the model is)\n"
        "- $\\partial L / \\partial w_b$: how the loss changes with the binary weight\n"
        "- $\\mathbf{1}_{|w| \\le 1}$: 1 if the hidden weight is within ±1, otherwise 0 (stops weights drifting forever)\n\n"
        "The model keeps hidden FP32 weights for learning and uses their signs for predicting. "
        "**Our BNN binarizes the token embedding table and the weights of all seven linear layers**. "
        "This includes the Q, K, V "
        "and attention output projections, both feed-forward layers, and the sentiment classifier. "
        "Activations, biases, position embeddings, normalization and softmax use FP32."
    )
    st.dataframe(
        pd.DataFrame({
            "Weight": [f"w{index}" for index in range(1, len(EXAMPLE_WEIGHTS) + 1)],
            "Original FP32": EXAMPLE_WEIGHTS,
            "Binary (sign)": np.where(EXAMPLE_WEIGHTS >= 0, 1, -1),
        }),
        hide_index=True,
    )


def show_spiking():
    st.subheader("5. Spiking Neural Networks (SNN)")
    st.markdown(
        "A **leaky integrate-and-fire (LIF)** neuron keeps a membrane voltage across timesteps. "
        "At each step it keeps a fraction of the previous voltage, adds input current, and checks "
        "a firing threshold. A spike is encoded as 1. A 0 means no spike."
    )

    st.latex(r"V_{\text{pre}}[t] = \beta \, V[t-1] + I[t]")
    st.markdown(
        "$V_{\\text{pre}}[t]$ is the voltage before reset, $\\beta$ is the fraction of voltage retained "
        "from the previous timestep, $I[t]$ is the input current, and $\\theta$ is the firing threshold.\n\n"
        "In the **fixed-reset example** below, the neuron fires when the voltage reaches or exceeds "
        "the threshold and resets to a fixed voltage of zero. Our model uses **discrete-time LIF with "
        "immediate subtractive reset** (snntorch.Leaky). It fires only when the voltage is strictly above "
        "the threshold and immediately subtracts that threshold. For a voltage of 1.084 and a threshold "
        "of 1.0, the fixed reset leaves 0.000 and our neuron leaves 0.084."
    )

    potentials, spikes = simulate_lif(np.full(20, 0.35), leak=0.8, threshold=1.0)
    data = pd.DataFrame({
        "Timestep": range(1, 21),
        "Membrane potential": potentials,
        "Spike": spikes,
    })
    voltage_axis = alt.Y("Membrane potential:Q", title="Membrane voltage before reset")
    line = alt.Chart(data).mark_line(point=True).encode(x="Timestep:Q", y=voltage_axis)
    threshold = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4], color="red").encode(y="y:Q")
    fired = alt.Chart(data[data["Spike"]]).mark_point(shape="triangle-up", size=150, filled=True, color="orange").encode(
        x="Timestep:Q", y=voltage_axis,
    )
    st.altair_chart(line + threshold + fired)
    st.caption(
        "Fixed-reset teaching example with constant input 0.35, β = 0.8, and θ = 1.0. "
        "Each orange triangle marks the pre-reset voltage at a spike. The example resets to zero."
    )
    st.markdown(
        "**Timesteps and accuracy.** More timesteps give the neurons longer to integrate and increase "
        "the work per forward pass. Accuracy depends on the data, training, and neuron settings. "
        "Models often perform best at the timestep count used during training. Our shipped model was "
        "trained for four timesteps. With the same weights on 2,048 validation examples, four steps "
        "scored 81.25% and eight steps scored 78.42%.\n\n"
        "**Energy in our app.** Silent neurons yield no energy savings from skipped work in our PyTorch "
        "model. It still updates their membrane voltages and runs dense operations at every timestep. "
        "Saving energy by skipping inactive events requires specialized hardware and runtimes."
    )

def show_quiz_progress():
    with st.container(border=True, key="lesson-card-quiz-progress"):
        st.subheader("Quiz progress", anchor=False)
        for column, (model, questions) in zip(st.columns(len(QUIZZES)), QUIZZES.items()):
            results = st.session_state.get(f"quiz_{model}_results", ())
            progress = sum(results) / len(questions)
            column.progress(progress, text=f"**{model}** {progress:.0%}")


def check_answers(model):
    st.session_state[f"quiz_{model}_results"] = tuple(
        st.session_state[f"quiz_{model}_{number}"] == correct
        for number, (_, _, correct, _) in enumerate(QUIZZES[model])
    )


def show_quiz(model):
    questions = QUIZZES[model]
    with st.container(border=True, key=f"quiz-card-{model.lower()}"):
        st.markdown("#### Confirm your understanding")
        with st.form(f"quiz_{model}", border=False):
            for number, (question, options, _, _) in enumerate(questions):
                st.radio(question, options, index=None, key=f"quiz_{model}_{number}")
            st.form_submit_button("Check Answers", type="primary", on_click=check_answers, args=(model,))

        results = st.session_state.get(f"quiz_{model}_results", ())
        for (question, _, correct, explanation), is_correct in zip(questions, results):
            if is_correct:
                st.success(f"**{question}** Correct. {explanation}")
            else:
                st.error(f"**{question}** The answer is *{correct}*. {explanation}")
        if results:
            st.metric("Score", f"{sum(results)} / {len(questions)}")


def render():
    st.header("Remember and Understand", anchor="beginner")

    with st.container(border=True, key="lesson-card-show_basics"):
        show_basics()
    for model, lesson in (
        ("FP32", show_transformer),
        ("INT8", show_quantization),
        ("BNN", show_binarization),
        ("SNN", show_spiking),
    ):
        with st.container(border=True, key=f"lesson-card-{lesson.__name__}"):
            lesson()
            show_quiz(model)
