<!-- Purpose:
Document the FP32 architecture, training command, checkpoint format, and checks.
-->

# FP32 sentiment transformer

Run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r FP-32/requirements.txt
python FP-32/Train.py
```

If `.venv` already exists, activate it and install the training requirements
before running the trainer. The Streamlit requirements alone do not install
`datasets`, which FP32 training needs to load SST-2.

Run the behavior checks with `python3 -m unittest discover -s FP-32 -v`.

## Training of the shipped checkpoint

The shipped `streamlit_app/checkpoints/fp32.pt` was trained from scratch on all
60,614 examples in the shared GLUE SST-2 training split. The trainer used
supervised cross-entropy with AdamW for five epochs, with batch size 64,
learning rate 0.0003, and seed 42. It evaluated the 6,735-example internal
validation split after each epoch and saved epoch 5 for its lowest validation
loss. The 872 labeled examples from the original GLUE validation split serve as
the held-out test set. The original training run's elapsed time is unavailable.
[Shared split and vocabulary](../data/README.md)

`Train.py` prepares the splits and vocabulary and saves the lowest-validation-loss
checkpoint. The default output path is independent of the terminal's working
directory. Importing `model.py` only defines the architecture.

Training uses CUDA when available and CPU otherwise. You can override settings:

```sh
python FP-32/Train.py --epochs 10 --batch-size 64 --learning-rate 0.0003 --device cpu
```

`--checkpoint PATH` changes the output location. `--seed` controls model
initialization and batch ordering; the shared data split keeps seed 42 so that
all variants use the same training vocabulary. Validation runs after every epoch;
the test split is kept out of training and checkpoint selection.

## Three-epoch fine-tuning comparison

Streamlit uses `streamlit_app/checkpoints/fp32_finetuned.pt`. This checkpoint
starts from epoch 5 of `fp32.pt` and uses the same additional epoch count, seed,
batch size, and learning rate as INT8. It uses FP32 weights throughout.
The INT8 and BNN training commands use the original `fp32.pt` as their source.

```sh
OMP_NUM_THREADS=4 python FP-32/Train.py \
  --init-checkpoint streamlit_app/checkpoints/fp32.pt \
  --epochs 3 --learning-rate 0.0001 --device cpu
```

The fine-tuning checkpoint stores the source checkpoint's digest and epoch.
The optimizer starts with fresh AdamW state, and the lowest validation loss
selects the fine-tuned checkpoint. These runs write to
`logs/fp32_finetuning_efficiency.jsonl` by default.

The third additional epoch had the lowest validation loss (0.3827).

| Checkpoint | SST-2 validation (6,735) | Held-out test (872) |
| --- | ---: | ---: |
| Original FP32 baseline | 81.04% | 78.33% |
| FP32 after three additional epochs | 82.41% | 79.24% |
| INT8 after three additional epochs | 82.32% | 79.24% |

## Training efficiency log

Training from scratch replaces `logs/fp32_efficiency.jsonl` with its current settings, data/setup
timings, per-epoch training and validation times, losses, accuracies, throughput,
process peak memory, and checkpoint size. The final record reports total wall/CPU
time and the best epoch. Failed or interrupted runs record their status and error.
Use `--log-file PATH` to override the output file. For example:

```sh
python FP-32/Train.py --log-file logs/fp32_experiment.jsonl
```

See [log format and measurement details](../logs/README.md).

| Component | Configuration |
| --- | --- |
| Token embedding | 6000 vocabulary entries, 64 features |
| Learned positional embedding | Up to 32 tokens, 64 features |
| Transformer encoder | One layer, two attention heads, 32 features per head |
| Encoder feedforward network | 64 → 128 → 64, ReLU |
| Normalization | Two layer norms, each following a residual addition |
| Sentence representation | Mean of non-padding token representations |
| Classification | Linear projection from 64 features to two logits |
| Precision | FP32 weights, floating activations, and gradients; integer token IDs |

The model has **419,650 trainable parameters**. The 128-wide feedforward layer
follows the architecture already specified in the project's main README.

## Connecting PyTorch modules

`FP32SentimentTransformer` inherits from `torch.nn.Module`. In `__init__`, calling
`super().__init__()` initializes PyTorch's module bookkeeping. Assigning layers to
`self` registers their parameters automatically. You do not manually connect graph
edges: tensor operations in `forward()` define the computation, and autograd
records those operations during training.

The data follows this path:

```text
strings → tokenizer → integer IDs [batch, tokens]
        → token embeddings + position embeddings [batch, tokens, 64]
        → dropout → one transformer encoder layer [batch, tokens, 64]
        → masked mean over tokens [batch, 64]
        → sentiment classifier [batch, 2]
```

`nn.TransformerEncoderLayer` supplies attention, feedforward layers, residuals,
dropout, and normalization. It is itself an `nn.Module`, so its child layers are
registered recursively. See the [official encoder layer documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html).

Call `model(input_ids)` to run the model. Train with the raw logits and integer
labels using `nn.CrossEntropyLoss`; apply softmax only when you want probabilities
for display or inference. See the [official loss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

`model.train()` enables dropout. `model.eval()` disables dropout, while
`torch.no_grad()` separately disables gradient tracking. `model.parameters()`
provides the optimizer's weights, and `model.state_dict()` provides named tensors
for saving a checkpoint. The code comments explain each of these at its use site.

## Using SST-2

The shared [`data/preprocessing.py`](../data/README.md) pipeline loads SST-2,
splits it, builds a training-only vocabulary, and saves it to
`data/vocabulary.json`. `Train.py` uses this pipeline automatically:

```sh
python FP-32/Train.py
```

To prepare the data without training, run `python3 -m data.preprocessing` from
the project root. Model code imports the shared `Vocabulary` and preprocessing
constants rather than defining its own. A training script can use:

```python
import torch
from data.preprocessing import prepare_data
from model import FP32SentimentTransformer

dataset, vocabulary = prepare_data()
train_data = dataset["train"]
input_ids = vocabulary.batch_encode(train_data["sentence"][:16])
labels = torch.tensor(train_data["label"][:16], dtype=torch.long)
model = FP32SentimentTransformer()
logits = model(input_ids)
loss = torch.nn.CrossEntropyLoss()(logits, labels)
```

The requirements include `datasets` for SST-2 loading. Existing vocabulary files
are reused after checking that their mapping matches the current training split.
For inference, restore the mapping using `Vocabulary.load()` from
`data.preprocessing`; there is no need to load SST-2 again. Preserve that JSON
file with model weights trained using it, and keep the tokenizer unchanged.

## Checkpoint loading

Each checkpoint contains `model_state_dict` (CPU tensors), the selected epoch's
metrics, model and training settings, class labels, and the shared vocabulary's
path and SHA-256 checksum. Only improvements in validation loss replace the
checkpoint; writes are atomic to preserve the previous file if saving fails.
The weights support `torch.load(..., weights_only=True)`.

After importing the architecture and shared vocabulary, Streamlit can load:

```python
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model = FP32SentimentTransformer(dropout=checkpoint["model_config"]["dropout"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
vocabulary = Vocabulary.load()

with torch.no_grad():
    probabilities = model(vocabulary.batch_encode([text])).softmax(dim=-1)
```

Keep the shared JSON vocabulary with the corresponding checkpoint. Its checksum
can be compared with `checkpoint["vocabulary_sha256"]` to verify the mapping.
The class label order is negative (0), positive (1).
