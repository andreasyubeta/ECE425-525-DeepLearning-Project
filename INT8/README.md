# INT8 sentiment transformer

This directory contains the post-training INT8 version of the project's FP32
SST-2 sentiment transformer. It uses the **same vocabulary, sequence length,
embedding dimension, attention-head count, FFN width, pooling rule, and two-class
classifier** as FP32.

## Quantization approach

The shipped INT8 checkpoint starts from epoch 5 of the FP32 model, which was
trained from scratch on 60,614 GLUE SST-2 examples. The INT8 stage is a
post-training conversion with **zero additional training or fine-tuning epochs**.
PyTorch determines the activation quantization parameters dynamically from the
inputs to each quantized linear layer, so the conversion stage uses the source
weights and requires no calibration dataset. The original conversion's elapsed
time is unavailable. A separate evaluation of the shipped INT8 checkpoint
measured **81.04% accuracy** on the shared 6,735-example SST-2 validation holdout.
[Source FP32 training](../FP-32/README.md#training-of-the-shipped-checkpoint) ·
[Shared validation report](../streamlit_app/checkpoints/validation_metrics.json)

The original PyTorch `MultiheadAttention` Q/K/V projection tensor is split into explicit
`q_proj`, `k_proj`, and `v_proj` Linear layers, while the original attention
output projection, two FFN Linear layers, and classifier are mapped directly.
Before quantization, this explicit implementation is numerically equivalent to
the FP32 encoder in evaluation mode.

Post-training dynamic INT8 quantization is then applied to these Linear layers:

- Q projection
- K projection
- V projection
- attention output projection
- FFN 64 -> 128
- FFN 128 -> 64
- sentiment classifier 64 -> 2

Their weights are stored as `qint8`. Dynamic quantized Linear modules accept and
return floating tensors, so embeddings, attention score matrix multiplication,
softmax, residual addition, LayerNorm, positional embeddings, and mean pooling
remain floating-point.

> PyTorch is migrating quantization development toward TorchAO. The eager
> `torch.ao.quantization.quantize_dynamic` API is used here because it is simple,
> CPU-friendly, and sufficient for this small educational model. If the project
> later targets production deployment, migrating the conversion function to
> TorchAO is recommended.

## Convert and evaluate

Run from the repository root after the FP32 checkpoint exists:

```bash
python INT8/Train.py
```

This will:

1. load the trained FP32 checkpoint;
2. map its weights into the explicit INT8-ready architecture;
3. quantize all explicit Linear layers to qint8;
4. evaluate the shared SST-2 validation and test splits;
5. save `streamlit_app/checkpoints/int8.pt`; and
6. save lightweight UI metrics to `streamlit_app/checkpoints/int8_metrics.json`.

To convert without downloading/evaluating SST-2:

```bash
python INT8/Train.py --skip-evaluation
```

Every conversion replaces `logs/int8_efficiency.jsonl`. It records conversion,
data preparation, evaluation, and export timings, evaluation throughput and
loss/accuracy, memory, parameter count, and checkpoint/model-state sizes.
`--skip-evaluation` leaves evaluation metrics unset. Use `--log-file PATH` to
choose a different replace-on-run file. See [log format and measurement details](../logs/README.md).

## Streamlit-facing outputs

Normal inference keeps the same FP32 API:

```python
logits = model(input_ids)  # [batch, 2]
```

For the interactive application, use:

```python
with torch.no_grad():
    result = model.forward_with_intermediates(input_ids)
```

`result` contains:

| Field | Shape | Streamlit use |
| --- | --- | --- |
| `logits` | `[B, 2]` | raw class scores |
| `probabilities` | `[B, 2]` | negative/positive probabilities |
| `prediction` | `[B]` | predicted class ID |
| `confidence` | `[B]` | confidence metric |
| `attention_weights` | `[B, 2, T, T]` | per-head attention heatmaps |
| `q`, `k`, `v` | `[B, 2, T, 32]` | Q/K/V feature heatmaps |
| `ffn_hidden` | `[B, T, 128]` | FFN activation heatmap |
| `encoded_tokens` | `[B, T, 64]` | optional internal representation |
| `sentence_features` | `[B, 64]` | pooled sentence representation |

Token labels for the heatmaps should be obtained from the shared
`data.preprocessing.Vocabulary.tokenize()` method in the app.

## Checkpoint metadata

`int8.pt` contains the quantized state dict plus:

- validation/test loss and accuracy;
- model configuration;
- quantization method and list of quantized layers;
- class-label order;
- shared vocabulary path and SHA-256 checksum;
- source FP32 epoch/accuracy;
- serialized FP32 and INT8 model-state sizes; and
- INT8/FP32 state-size ratio.

The JSON metrics file makes the non-interactive performance/model-size metrics
easy for Streamlit to display without loading SST-2.

## Loading for inference

```python
from model import load_int8_checkpoint
from data.preprocessing import Vocabulary

model, checkpoint = load_int8_checkpoint("streamlit_app/checkpoints/int8.pt")
vocabulary = Vocabulary.load()
input_ids = vocabulary.batch_encode(["this movie was great"])

with torch.no_grad():
    output = model.forward_with_intermediates(input_ids)
```

INT8 inference is CPU-oriented.

## Tests

From the repository root:

```bash
python -m unittest discover -s INT8 -v
```

The tests verify FP32-equivalent weight mapping, qint8 Linear weights, expected
Streamlit tensor shapes, close FP32/INT8 predictions, padding behavior, and INT8
checkpoint restoration.
