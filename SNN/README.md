# Spiking Transformer for SST-2

The implementation uses the project's SST-2 loader, seeded splits, 6,000-token
vocabulary and checkpoint conventions. It shares encoded batches with FP32 and
INT8 and writes per-epoch metrics with the existing efficiency logger. Streamlit
uses the same vocabulary for arbitrary text and stores instrumented results per
session.

## Architecture

The default model uses up to 32 tokens, 64 features, two encoder blocks, four
attention heads, 128 feed-forward hidden features, and four simulated timesteps.
The walkthrough follows one forward pass of `SNNSentimentTransformer`.
[Model code](model.py)

| Representation | Shape | Values |
| --- | --- | --- |
| Token IDs | `[B,N]` | Vocabulary indices |
| Input current and membrane state at one step | `[B,N,D]` | Continuous |
| Input, attention, and block spike histories | `[T,B,N,D]` | Binary |
| Per-head Q, K, V at one step | `[B,H,N,D/H]` | Binary |
| Attention co-activation history per block | `[T,B,H,N,N]` | Counts |
| FFN hidden spike history | `[T,B,N,F]` | Binary |
| Post-reset membrane histories | Same shape as the corresponding spike histories | Continuous |
| Pooled input and output rates | `[T,B,2D]` | Spike rates |
| Cumulative and final class logits | `[T,B,2]` and `[B,2]` | Continuous |

`B` is batch size, `N` is sequence length, `D` is embedding width, `H` is
head count, `F` is feed-forward width, and `T` is simulation length.

### From shared token IDs to current

The shared vocabulary lowercases and tokenizes text, then maps each token to an
integer. With the committed vocabulary, “Not good!” becomes `[35, 47, 550]`
followed by padding IDs (`0`). The SNN uses those same IDs as FP32, INT8, and
BNN, with its own learned embedding table. During training, the batch loader
trims trailing padding shared by the whole batch. Each remaining padded
position is masked before every spiking update. [Shared tokenizer](../data/preprocessing.py) ·
[Batch collation](Train.py#L37-L53)

Inside `_simulate`, the token IDs select rows from the SNN's token embedding
table, and the positions `0…N−1` select rows from its position embedding table.
The model adds them and broadcasts a learned per-feature bias over every
position to produce one current tensor:

```python
positions = torch.arange(input_ids.shape[1], device=input_ids.device)
embedding = self.token_embedding(input_ids) + self.position_embedding(positions)
current = embedding + self.input_bias  # [B, N, D]
```

On a fresh model, token embeddings start with standard deviation `0.06` and
position embeddings with `0.005`, both centered at zero. The padding row starts
at zero. The bias starts as 64 values evenly spaced from `0.05` to `0.9` at the
default width, so features begin at different distances from the firing
threshold. [Embedding initialization](model.py#L188-L202)

### Simulation time and LIF spikes

`_simulate` computes that input current once, then loops over
`self.neuron_settings.timesteps`. Each iteration feeds the same current into
the input encoder for **all** token positions, then runs both encoder blocks in
order with their existing weights. Token position identifies a word slot.
Simulation time counts repeated updates of the network on the same sentence.
The membrane carried from the previous iteration lets a constant input produce
a varying spike pattern. Detailed inference stacks the recorded tensors along
a new leading time axis. [Simulation loop](model.py#L226-L260)

Every spiking stage calls its own `snntorch.Leaky` module from snnTorch 0.9.4.
The default decay `beta` is `0.9`, the threshold is `1.0`, and the module uses
`reset_mechanism="subtract"` with `reset_delay=False`. The module stores a
separate membrane value for each batch item, token slot, and feature. Its first
call starts that state at zero. For this configuration the update is equivalent
to the following pseudocode, where `spike` denotes the hard forward value:

```python
prior_reset = (previous_membrane > threshold).float().detach()
charge = beta * previous_membrane + current - prior_reset * threshold
spike = (charge > threshold).float()
membrane = charge - (spike - prior_reset) * threshold
```

The last line compensates for the prior reset flag and leaves the new state
equal to `beta * previous_membrane + current - spike * threshold`. Firing
requires a strict threshold crossing, and subtracting one threshold preserves
any excess charge. For example, one neuron receiving `0.60` each step emits
`[0, 1, 0, 1]`, with stored membranes `[0.6000, 0.1400, 0.7260, 0.2534]`.
The app plots the stored membrane and can reconstruct the integrated voltage
before the current spike's subtraction by adding `spike * threshold`.
[Neuron factory and padding mask](model.py#L59-L74) ·
[snnTorch Leaky documentation](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html)

### How Q, K, and V are initialized and computed

Each block owns one bias-free `nn.Linear(D, 3 * D)`. At the default width its
floating-point weight tensor is `[192,64]`, with successive 64-row slices for
query, key, and value. The model uses PyTorch's default linear initialization,
Kaiming uniform with `a=sqrt(5)`, equivalent here to sampling uniformly in
`[-0.125, 0.125]`. Training seeds PyTorch before constructing the model.
Loading a saved checkpoint restores the learned weights. [Attention projection](model.py#L123-L144) ·
[Training setup](Train.py#L126-L155) · [Checkpoint restoration](checkpoint.py)

On each timestep the layer applies the fused projection to the incoming spike
tensor and splits the resulting currents with `self.qkv(spikes).chunk(3, dim=-1)`.
Each slice gets its own feature-wise layer normalization (`eps=0.02`), is
multiplied by `0.65`, and drives its own LIF state. That is where Q, K, and V
become binary. The model then splits each 64-feature spike vector into four
16-feature heads, producing tensors of shape `[B,4,N,16]`. The projection
weights stay shared across timesteps, while the three LIF states evolve
independently. [Q/K/V forward pass](model.py#L138-L144)

### How attention scores become new spikes

Within one head, the attention entry `C[i,j]` is the dot product between the
binary query at token position `i` and the binary key at position `j`. If both
spike on three of the same channels, the score is `3`. Each entry can range
from 0 to 16 at the default width. Padded query rows and key columns stay at
zero because their Q and K channels never fire. The code uses these counts
directly to combine the value spikes:

```python
coactivation = q @ k.transpose(-1, -2)  # [B, H, N, N]
scale = (math.sqrt(self.head_dim) * token_count.unsqueeze(1)).reciprocal()
context = ((coactivation @ v) * scale).transpose(1, 2).flatten(-2)
```

The divisor is `sqrt(D/H)` times the number of valid tokens in that sentence.
The model rejoins the heads, normalizes the context, multiplies it by `0.65`,
and applies another LIF stage. The heatmap records the raw `coactivation` from
before this scaling and LIF stage. Its instantaneous mode selects one timestep,
and its cumulative and average modes aggregate from step one through the chosen
step. The scores are counts with no softmax across tokens. [Attention computation](model.py#L145-L155) ·
[Heatmap selection](../streamlit_app/snn_views.py#L188-L214) ·
[Spikformer](https://arxiv.org/abs/2209.15425) ·
[Spike-driven Transformer](https://arxiv.org/abs/2307.01694)

### From attention to the sentiment logits

The block linearly projects the attention context spikes and adds a shortcut
equal to `0.5 * incoming_spikes` to the normalized, scaled projection current.
A LIF stage turns that sum into the block's attention-output spikes. The
feed-forward path expands from 64 to 128 features, spikes, projects back to 64,
and adds `0.5 * attention_output_spikes` before its last LIF stage. Adding the
shortcuts before firing keeps each block's output binary. [Encoder block](model.py#L158-L182)

At each timestep, the model averages the last block's spikes across valid tokens
and does the same for the input encoder spikes. Concatenating those two
64-feature averages gives 128 input features for the readout. After averaging
the concatenated features over all timesteps, the linear classifier returns one
negative and one positive logit per sentence. In instrumented inference the
same classifier also reads the running average at each timestep, which drives
the temporal prediction chart. [Readout](model.py#L235-L253) ·
[SpikeBERT](https://arxiv.org/abs/2308.15122)

## Backpropagation through time

Each training batch runs the full simulation with gradients enabled. The
trainer computes one cross-entropy loss from the final `[B,2]` logits and the
SST-2 class labels. Cross-entropy applies log-softmax internally. Averaging over
time sends a direct gradient from the classifier to each timestep's pooled
features, including both the input-encoder and final-block branches. The running
predictions in the chart are additional inference outputs. [Batch training loop](Train.py#L56-L81)

The firing operation uses snnTorch's `fast_sigmoid(slope=3.0)` for its custom
backward pass. In the forward pass it saves the threshold offset
`x = charge - threshold` and returns a hard `0` or `1`. In backward it sends the
incoming gradient through the following multiplier:

```python
grad_charge = grad_spike / (1 + 3.0 * abs(charge - threshold)) ** 2
```

This lets weight changes receive a learning signal from both silent and firing
neurons, with the largest multiplier near threshold. The prior reset flag is
detached. The current spike stays in the graph, including its contribution to
the subtractive reset. If `g` is the multiplier above, holding the step's
current fixed gives the local membrane-to-membrane derivative
`beta * (1 - threshold * g)`. A later timestep can therefore send gradients
back through earlier membrane states as well as through the usual projection,
normalization, matrix-multiplication, and residual paths. [Neuron configuration](model.py#L59-L66) ·
[Surrogate gradient learning](https://arxiv.org/abs/1901.09948)

PyTorch records each iteration of the simulation loop and reuses the same
parameters at every timestep. With one call to `loss.backward()`, it sums
their gradients across time and traces them back through the two encoder blocks
and the input embeddings. The `finally` block clears the modules' references
to the membrane tensors for the next batch. The loss's autograd graph still
holds the tensors it needs for the current backward pass. [Simulation and cleanup](model.py#L235-L260)

The trainer clears previous parameter gradients before each batch, clips the
combined gradient norm (default `1.0`), and steps AdamW after backpropagation.
It updates the embedding tables, input bias, linear projections, normalization
parameters, and classifier. Decay and threshold are configuration buffers and
timestep count is a loop setting. With a positive `--sparsity-weight`, the loss
also includes the valid-position firing rate. The spike counts then stay in the
graph, with the final representation alias excluded to avoid double-counting.
At the default weight of zero, the counts are detached metrics. [Batch update](Train.py#L56-L81) ·
[Spike counting](model.py#L90-L104) · [Configurable neuron buffers](model.py#L204-L210)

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

The committed `streamlit_app/checkpoints/snn.pt` was trained from scratch on
12,000 training rows with 2,048 internal validation rows. The six-epoch run
took about 194 seconds on an Apple arm64 CPU with four PyTorch threads.
Training loss fell from 0.5885 to 0.1688. The selected checkpoint was epoch 3
with validation loss 0.4257 and accuracy 81.25%. Its validation firing rate
was 9.65%, including 31.38% at the input encoder and 2.14% at the second block's
attention context. Both attention blocks produced spikes.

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
