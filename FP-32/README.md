# FP32 sentiment transformer

Run from the repository root:

```sh
python3 -m pip install -r FP-32/requirements.txt
python3 FP-32/model.py
```

Run the behavior checks with `python3 -m unittest discover -s FP-32 -v`.

The script demonstrates vocabulary construction, one training step, and inference
on four small examples. It does not download data. Its predictions are not useful
until the model has been trained on a real sentiment dataset.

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

From a script inside `FP-32`, import the model with
`from model import FP32SentimentTransformer, Vocabulary`. Build the vocabulary from
`train_data["sentence"]` supplied by the existing `data/load_sst2.py` loader:

```python
import torch

vocabulary = Vocabulary(train_data["sentence"])
input_ids = vocabulary.batch_encode(train_data["sentence"][:16])
labels = torch.tensor(train_data["label"][:16], dtype=torch.long)
model = FP32SentimentTransformer()
logits = model(input_ids)
loss = torch.nn.CrossEntropyLoss()(logits, labels)
```

The loader needs the separate `datasets` package. Use the training-step pattern
in `demo()` repeatedly over shuffled training batches and epochs, then evaluate
on validation data with `eval()` and `no_grad()`. Reuse the training vocabulary for
validation and inference to avoid vocabulary leakage. It keeps the 5998 most
frequent ordinary tokens, plus `<pad>` and `<unk>`; smaller corpora naturally use
fewer entries. Each sentence is truncated or padded to 32 tokens.

Save the vocabulary mapping alongside the model's `state_dict`, as shown in the
code. Keep the same tokenizer when reloading. This implementation provides the
architecture and an API demonstration; it does not include a full SST-2 training
run or a trained checkpoint.
