# INT8 sentiment transformer

This directory contains the INT8 version of the project's FP32 SST-2 sentiment
transformer. It uses the **same vocabulary, sequence length,
embedding dimension, attention-head count, FFN width, pooling rule, and two-class
classifier** as FP32.

## Quantization approach

The INT8 model starts from epoch 5 of the FP32 model. Each of the 6,000 learned
token rows is converted to 64 signed bytes using symmetric quantization with
one FP32 scale per row. During fine-tuning, the forward pass uses those rounded
values and the straight-through estimator sends gradients to latent FP32
embedding weights. The rest of the transformer uses FP32 during optimization.
Export stores the byte table and row scales. Inference decodes only the chosen
rows as FP32 and returns zeros for padding. [Source FP32 training](../FP-32/README.md#training-of-the-shipped-checkpoint)

The original PyTorch `MultiheadAttention` Q/K/V projection tensor is split into explicit
`q_proj`, `k_proj`, and `v_proj` Linear layers, while the original attention
output projection, two FFN Linear layers, and classifier are mapped directly.
Before quantization, this explicit implementation is numerically equivalent to
the FP32 encoder in evaluation mode.

Each inference export applies dynamic INT8 quantization to these linear layers:

- Q projection
- K projection
- V projection
- attention output projection
- FFN 64 -> 128
- FFN 128 -> 64
- sentiment classifier 64 -> 2

Their weights are stored as `qint8`. PyTorch chooses activation quantization
parameters inside the linear operators at runtime. Looked-up token vectors,
position embeddings, attention score products, softmax, residuals, LayerNorm,
and mean pooling use FP32.

> PyTorch is migrating quantization development toward TorchAO. The eager
> `torch.ao.quantization.quantize_dynamic` API is used here because it is simple,
> CPU-friendly, and sufficient for this small educational model. If the project
> later targets production deployment, migrating the conversion function to
> TorchAO is recommended.

## Fine-tune and evaluate

Run from the repository root after the FP32 checkpoint exists:

```bash
OMP_NUM_THREADS=4 python INT8/Train.py --epochs 3 --learning-rate 0.0001
```

The trainer evaluates the converted model before training, fine-tunes with
AdamW and supervised cross-entropy, and evaluates a packed export after each
epoch. It selects the export with the lowest validation loss, evaluates it on
the labeled test set, and writes `streamlit_app/checkpoints/int8.pt` and
`int8_metrics.json`. Run `python -m streamlit_app.evaluate_checkpoints` to
refresh the comparison report after replacing a shipped checkpoint.

Use `--epochs 0` to convert and evaluate without fine-tuning. To convert
without loading SST-2:

```bash
python INT8/Train.py --skip-evaluation
```

Every run replaces `logs/int8_efficiency.jsonl`. It records conversion,
fine-tuning, evaluation and export timings, epoch metrics, memory, parameter
count, and checkpoint/model-state sizes.
`--skip-evaluation` leaves evaluation metrics unset. Use `--log-file PATH` to
choose a different replace-on-run file. See [log format and measurement details](../logs/README.md).

## Measured results

The shipped run used all 60,614 training examples, batch size 64, seed 42,
and three epochs at learning rate 0.0001. Fine-tuning took about 32 seconds on
an Apple arm64 CPU with four PyTorch threads, including the initial validation
and per-epoch export and validation. Epoch 3 had the lowest validation loss.

| Check | Examples | Loss | Accuracy |
| --- | ---: | ---: | ---: |
| Packed export before fine-tuning | 6,735 | 0.4076 | 81.01% |
| Selected export validation | 6,735 | 0.3819 | 82.32% |
| Held-out labeled test | 872 | 0.4416 | 79.24% |

The table uses **408,000 bytes (398.4 KiB)**, including 24,000 bytes of row
scales. That is 73.4% smaller than the 1,536,000-byte FP32 token table.
Estimated model parameter storage is **451,912 bytes (441.3 KiB)**, down
73.1% from the FP32 model. The serialized model state is 452.7 KiB.
Parameter storage excludes vocabulary, runtime buffers, and backend packing
overhead for the linear layers. [Run metrics](../streamlit_app/checkpoints/int8_metrics.json) ·
[Shared validation report](../streamlit_app/checkpoints/validation_metrics.json)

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
- linear quantization, token storage format, and fine-tuning settings;
- class-label order;
- shared vocabulary path and SHA-256 checksum;
- source FP32 epoch/accuracy;
- serialized FP32 and INT8 model-state sizes; and
- INT8/FP32 state-size ratio.

The JSON metrics file also records the measured accuracy and storage for
offline inspection.

## Loading for inference

```python
import torch

from INT8.model import load_int8_checkpoint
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
