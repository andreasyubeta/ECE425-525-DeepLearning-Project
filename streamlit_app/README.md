# Transformer Explorer

In **Apply and Analyze**, type one sentence or choose a preset. Select FP32,
INT8, BNN, or SNN and click **Run all variants**. The summary compares their
sentiment predictions and confidence using the same sentence. FP32, INT8, and
BNN show per-head attention, Q/K/V features, and feed-forward activations.
With FP32 in the run, **Show difference from FP32** displays the differences
for INT8 and BNN. The SNN has separate spiking activity charts.

## Run locally

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

Open http://localhost:8501 if the browser does not open automatically.

## Validation and deployment estimates

The comparison table appears after **Run all variants**. It shows validation
accuracy, estimated parameter memory, and estimated forward bit operations for
each model in the run.

- **Validation accuracy** for the shipped checkpoints uses the same 6,735-row
  SST-2 holdout (seed 42, 10% of GLUE's training split). The table uses the
  checkpoint's trained settings, including for SNN. The report matches by SHA-256
  and falls back to saved checkpoint metrics for other checkpoints.
- **Parameter memory** counts the raw bytes for trainable weights and biases.
  FP32 and SNN store FP32 parameters. INT8 stores the seven linear weight tensors
  at eight bits, with the embeddings, biases, and normalization parameters in
  FP32. The shipped BNN assumes packed one-bit weights in all seven linear
  layers and an FP32 remainder. The
  estimate excludes metadata, activations, and runtime allocation.
- **Forward bit operations** count the dense linear and attention multiply-accumulates
  for one sentence at the post-truncation token count. Each MAC costs the product
  of its operand widths plus its accumulator width. INT8 uses eight-bit operands
  and 32-bit accumulators for dynamic linear layers. BNN uses one-bit weights in
  each binary linear layer with FP32 activations and accumulators. SNN uses one-bit spikes, FP32
  projection weights, and integer count widths sized for Q–K and count–V
  accumulation. SNN repeats the encoder at the current timestep count and runs
  the classifier once. The estimate excludes elementwise operations and SNN
  neuron updates. Actual PyTorch CPU execution uses the framework's kernels.

With the training dependencies installed, regenerate the shared validation
report from the repository root.

```bash
python -m streamlit_app.evaluate_checkpoints
```

## Explore the spiking Transformer

Open **SNN settings** in Apply and Analyze. Select the included `snn.pt` or choose
another `snn*.pt` file from `streamlit_app/checkpoints/`. The panel shows the
checkpoint epoch and compares trained and active neuron settings. Once text has
been submitted, adjusting timesteps, threshold, or membrane decay reruns that
text. **Restore trained settings** restores the three values. Changes can affect
accuracy. Each inference uses a private copy of the loaded model and keeps
telemetry in the current session.

- **Spike raster** shows the binary spike train for a selected token, layer,
  sublayer, and range of neurons.
- **Membrane potential** traces one neuron's pre- and post-reset voltage and
  marks threshold and firing events.
- **Attention co-activation** displays shared active query and key features for
  each token pair. Choose a layer, head, and timestep. Cumulative and average
  modes cover the steps from one through the selected timestep.
- **Sparsity** shows padding-free spike counts, firing rates, the model parameter
  count, and per-step and cumulative spikes.
- **Temporal prediction** shows class probabilities as the readout accumulates
  activity over the simulation.

The displayed CPU latency includes telemetry collection. Inference uses dense
PyTorch operations. To train a checkpoint, run `python -m SNN.Train` after
installing [SNN training dependencies](../SNN/requirements.txt).
See the [SNN development report](../SNN/README.md) for experiments and commands.

## Checkpoints and tests

The project README lists how the four shipped checkpoints were trained or
converted, including their SST-2 splits, epoch counts, and available timings.
[Training and fine-tuning summary](../README.md#training-and-fine-tuning)

The app validates the shared `data/vocabulary.json` against each checkpoint.
Inference uses the committed files offline. SST-2 and `datasets` are needed for
training and experimental evaluation. Revisions to the checkpoint, vocabulary,
or validation report refresh cached models. Changing a visualization reuses
submitted results for that session.

From the repository root:

```bash
python -m unittest data.test_vocabulary_compatibility streamlit_app.test_inference streamlit_app.test_app streamlit_app.test_snn streamlit_app.test_metrics -v
python -m unittest discover -s FP-32 -v
python -m unittest discover -s INT8 -v
python -m unittest discover -s BNN -v
```
