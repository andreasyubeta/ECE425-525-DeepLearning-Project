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

The app validates the shared `data/vocabulary.json` against each checkpoint.
Inference uses the committed files offline. SST-2 and `datasets` are needed for
training and experimental evaluation. Checkpoint and vocabulary revisions refresh
cached models. Changing a visualization reuses submitted results for that session.

From the repository root:

```bash
python -m unittest data.test_vocabulary_compatibility streamlit_app.test_inference streamlit_app.test_app streamlit_app.test_snn -v
python -m unittest discover -s FP-32 -v
python -m unittest discover -s INT8 -v
python -m unittest discover -s BNN -v
```
