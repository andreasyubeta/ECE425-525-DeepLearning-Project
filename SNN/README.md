# Spiking Transformer for SST-2

The implementation uses the project's SST-2 loader, seeded splits, 6,000-token
vocabulary and checkpoint conventions. It shares encoded batches with FP32 and
INT8 and writes per-epoch metrics with the existing efficiency logger. Streamlit
uses the same vocabulary for arbitrary text and stores instrumented results per
session.

## Architecture

The default model uses 32 token positions, 64 embedding features, two encoder
blocks, four attention heads, a 128-feature feed-forward hidden layer, and four
simulation steps. Trainable token and position embeddings plus a learned feature
bias form a constant current at the input encoder. The bias starts over a range
of currents so features begin at different distances from threshold.

| Representation | Shape | Values |
| --- | --- | --- |
| Token IDs | `[B,N]` | Vocabulary indices |
| Embedding-derived input current | `[B,N,D]` | Continuous |
| Input, attention, and block spike histories | `[T,B,N,D]` | Binary |
| Per-head Q, K, V | `[T,B,H,N,D/H]` | Binary |
| Attention co-activations | `[T,B,H,N,N]` | Counts |
| FFN hidden spikes | `[T,B,N,F]` | Binary |
| Post-reset membrane histories | Same as their spike histories | Continuous |
| Pooled features from input and final block | `[T,B,2D]` | Spike rates |
| Cumulative and final class logits | `[T,B,2]` and `[B,2]` | Continuous |

`N` is token position, `T` is simulation time, `B` is batch size, `D` is
embedding width, `H` is the head count, and `F` is the feed-forward width. The
model processes one timestep at a time. Instrumented inference stacks detached
CPU histories. Training retains only the state required for backpropagation
through time and optional stage-count reductions.

Each head forms binary Q, K, and V with linear projections, layer normalization,
and independent snnTorch LIF states. At each step it computes
`C = Q @ K.transpose(-1,-2)` and `context = (C @ V) / (sqrt(D/H) * valid_tokens)`.
Layer normalization and a fixed current gain condition the attention current
before another LIF layer. This follows the Spikformer attention pattern and uses
counts directly in place of softmax. The attention output projection and each
FFN stage drive new LIF updates. Residual spikes contribute current before the
next threshold, preserving binary communication between blocks. Padding currents
are zeroed, so padding contributes to neither co-activations nor readout and
activity denominators. [Spikformer](https://arxiv.org/abs/2209.15425) ·
[Spike-driven Transformer](https://arxiv.org/abs/2307.01694)

The supervised readout concatenates the valid-token mean rates from the input
encoder and final block and averages them over time. The shorter binary skip
gives the linear classifier and its gradient direct access to lexical activity.
This compromise lets the head use both lexical and contextual spikes. The
progressive readout applies the same classifier to the running mean, with
softmax used for displayed class probabilities. The text adaptation is trained
from scratch. [SpikeBERT](https://arxiv.org/abs/2308.15122)

### Neuron dynamics

All stateful neurons use `snntorch.Leaky` from snnTorch 0.9.4. The defaults are
beta 0.9, firing threshold 1.0, and fast-sigmoid surrogate slope 3. On each step,
the neuron integrates `pre = beta * previous_membrane + current`, emits one spike
when `pre > threshold`, and immediately subtracts one threshold when it fires
(`reset_mechanism="subtract"`, `reset_delay=False`). The implementation retains
post-reset membrane across timesteps and clears it between forwards.
Backpropagation through time uses snnTorch's surrogate derivative across the
hard firing operation. The membrane chart reconstructs pre-reset potential by
adding one threshold for each recorded firing event.
[snnTorch Leaky documentation](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html) ·
[Surrogate gradient learning](https://arxiv.org/abs/1901.09948)

## Training and inference

From the repository root, in an activated Python environment:

```bash
python -m pip install -r SNN/requirements.txt -r streamlit_app/requirements.txt
python -m SNN.Train --help
python -m SNN.Train --device auto
python -m streamlit run streamlit_app/app.py
```

Automatic device selection tries CUDA, then Apple MPS, then CPU. For an older
NVIDIA GPU, install a PyTorch build compiled for that GPU before installing the
training requirements. Use `--device cpu --threads 4` for the measured CPU setup.

The trainer uses AdamW, cross-entropy, gradient clipping and early stopping.
It selects minimum internal validation loss and writes a portable best-epoch
checkpoint, including the model and neuron settings, class order, and vocabulary
fingerprint. Per-epoch firing rates, spike totals, loss, accuracy, and timing go
to `logs/snn_efficiency.jsonl`. The default sparsity penalty is zero.
`--sparsity-weight` adds a penalty proportional to mean firing rate. Try a small
run without replacing the demo checkpoint:

```bash
python -m SNN.Train --device cpu --threads 4 --train-limit 256 --validation-limit 128 \
  --epochs 2 --checkpoint /tmp/snn-smoke.pt --log-file /tmp/snn-smoke.jsonl
```

Use the **SNN** text field in the app, select a trained checkpoint and submit.
Additional `snn*.pt` files in `streamlit_app/checkpoints/` become selectable.
Changing timesteps, threshold or decay reruns the submitted text with a private
copy of the checkpoint model. See the [Streamlit guide](../streamlit_app/README.md).

The same inference function can be used from Python:

```python
from streamlit_app.inference import run_inference
from SNN.model import NeuronSettings

result = run_inference(
    "SNN",
    "It has a generous spirit and a terrific cast.",
    settings=NeuronSettings(timesteps=4, threshold=1.0, beta=0.9),
)
print(dict(zip(result["class_labels"], result["probabilities"].tolist())))
```

## Evaluation protocol

The shared split uses seed 42. It reserves 6,735 of the official training rows
for internal validation and trains on the other 60,614. The vocabulary was
built from the latter split. Subset runs take the first rows of each seeded
split and use the same training-derived mapping as FP32. The 872 labeled GLUE
validation examples form the final test set. GLUE's official test labels are
held by the benchmark.

Use internal validation for tuning and run the final test at the trained
neuron settings:

```bash
python -m SNN.evaluate --device cpu --threads 4 --split validation \
  --timesteps 1 2 4 8 16 --thresholds 0.75 1.25 --betas 0.7 --compare-fp32
python -m SNN.evaluate --device cpu --threads 4 --split test --compare-fp32
```

The evaluation perturbs one inference-time setting at a time. It records accuracy,
cross-entropy, padding-free activity, and median model-only latency for up to 20
warm batch-one inputs. Classifier readout latency includes simulation and excludes
tokenization, model loading, and telemetry. Co-activation maps count internal
interactions. Dense PyTorch matmuls execute regardless of the number of spike
events. Event sparsity is a model measure.

## Measured CPU results

The 32-example SST-2 overfit check reduced training loss from 0.7454 to 0.0491
and reached 96.88% training accuracy over 40 epochs. It verified learning on
a small sample. Its 64-example validation split was separate.

The shipped `streamlit_app/checkpoints/snn.pt` was trained from scratch on
12,000 examples from the shared GLUE SST-2 training split. It used a separate
2,048-example subset of the internal validation split for checkpoint selection.
Training used AdamW with cross-entropy, backpropagation through four simulation
steps, and snnTorch's fast-sigmoid surrogate gradient. The selected run used
seed 42, batch size 32, learning rate 0.002, and a gradient norm cap of 1.0.

The six-epoch run took about 194 seconds end to end on an Apple arm64 CPU with
four PyTorch threads. The training phases took 176 seconds, and validation took
14 seconds. Training loss fell from 0.5885 to 0.1688. Epoch 3 had the lowest
validation loss (0.4257) and was saved with 81.25% validation accuracy on the
subset. Its validation firing rate was 9.65%, including 31.38% at the input
encoder and 2.14% at the second block's attention context. Both attention blocks
produced spikes.

```bash
python -m SNN.Train --device cpu --threads 4 --train-limit 12000 \
  --validation-limit 2048 --epochs 6 --learning-rate 0.002
```

The following evaluation used all 872 held-out labeled examples at the
respective trained settings.

| Model | Parameters | Saved training loss | Saved validation loss | Held-out loss | Accuracy | Median CPU forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SNN, 4 steps | 453,954 | 0.2829 | 0.4257 | 0.4890 | 76.03% | 4.34 ms |
| Existing FP32 | 419,650 | 0.4220 | 0.4075 | 0.4544 | 78.33% | 0.16 ms |

The SNN emitted 7,069,569 spikes at 90.74% overall sparsity. FP32's hidden
feed-forward ReLU had 53.07% zeros across valid positions. That fraction
describes a continuous activation tensor, while SNN sparsity measures binary
events over time. Both models used the same tokenizer and held-out examples.
The existing FP32 checkpoint used a different training budget and encoder
capacity. The latency gap reflects these implementations running dense CPU
kernels, with the SNN repeating its encoder at each simulation step.

### Inference-time settings sweep

All rows use the same epoch-3 weights and 2,048 internal validation examples.
The trained settings are four steps, threshold 1.00, and decay 0.90.

| Steps | Threshold | Decay | Loss | Accuracy | Spike sparsity | Total spikes | Median CPU forward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.00 | 0.90 | 0.6833 | 58.45% | 99.97% | 5,672 | 1.14 ms |
| 2 | 1.00 | 0.90 | 0.4632 | 78.22% | 95.26% | 2,021,963 | 2.14 ms |
| 4 | 1.00 | 0.90 | 0.4257 | 81.25% | 90.35% | 8,237,623 | 4.02 ms |
| 8 | 1.00 | 0.90 | 0.5416 | 78.42% | 86.71% | 22,673,094 | 7.93 ms |
| 16 | 1.00 | 0.90 | 0.7391 | 72.75% | 84.42% | 53,166,929 | 15.70 ms |
| 4 | 0.75 | 0.90 | 0.5270 | 81.98% | 81.50% | 15,783,359 | 4.05 ms |
| 4 | 1.25 | 0.90 | 0.4673 | 77.10% | 95.02% | 4,249,349 | 4.05 ms |
| 4 | 1.00 | 0.70 | 0.4231 | 80.81% | 91.64% | 7,132,671 | 4.05 ms |

The one-step perturbation emitted few spikes and reached 58.45% accuracy.
Two steps took about half the CPU time of four, with accuracy falling by
2.93 percentage points. At four steps, lowering the threshold to 0.75
nearly doubled spike counts and slightly increased accuracy while worsening
cross-entropy. Extending simulation beyond four steps raised both activity
and latency and reduced accuracy. These figures describe changes to a
checkpoint trained at four steps.

## Verification and code map

| Component | Files |
| --- | --- |
| Architecture and neuron tests | `SNN/model.py`, `SNN/test_model.py` |
| SST-2 training, loading, experiments, and checkpoint tests | `SNN/Train.py`, `SNN/checkpoint.py`, `SNN/evaluate.py`, `SNN/test_training.py`, `training_data.py` |
| Dashboard, inference, charts, and compatibility checks | `streamlit_app/app.py`, `streamlit_app/inference.py`, `streamlit_app/snn_views.py`, `streamlit_app/charts.py`, `streamlit_app/test_*.py` |

snnTorch 0.9.4 is the new dependency for LIF dynamics and fast-sigmoid surrogate
gradients. Training reuses the project's PyTorch and Hugging Face datasets
requirements. The app uses its existing Streamlit, Altair, and pandas stack.

```bash
python -m unittest SNN.test_model SNN.test_training streamlit_app.test_snn -v
```

The architecture tests exercise the installed library's exact threshold and
reset convention, binary Q/K/V, padding-free attention and pooling, gradient
flow into attention and embeddings, independent forwards, and changed simulation
lengths. Integration checks cover checkpoint restoration, validation against the
training vocabulary, all five SNN views, session isolation, and settings reset.
The CPU run passed 54 automated checks across SNN, shared data and logging,
Streamlit, FP32, and INT8.

## Follow-up experiments

Train each timestep budget separately to compare it with inference-time
perturbations from a four-step model. Keep the data split, seed, and optimization
settings fixed. Save each checkpoint and log under its own name.

```bash
for steps in 1 2 4 8; do
  python -m SNN.Train --timesteps "$steps" --seed 42 \
    --checkpoint "/tmp/snn-t$steps.pt" --log-file "/tmp/snn-t$steps.jsonl"
done
```

Run matched `--sparsity-weight 0` and `--sparsity-weight 0.02` training jobs and
compare validation loss, accuracy, and per-stage activity. An ablation of
the direct input-to-readout skip would measure the contribution of contextual
spikes. Separately trained timestep variants, a full-data SNN run and GPU
measurements remain proposed.
