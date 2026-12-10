# Binary-weight Transformer for SST-2

The shipped BNN starts from the trained FP32 SST-2 checkpoint and uses binary
weights in the token embedding table and all seven linear layers.

| Part | Binary-weight layers |
| --- | --- |
| Token lookup | 6,000 tokens × 64 values, packed at one bit per value |
| Self-attention | Query, key, value, and attention output projections |
| Feed-forward network | Expansion from 64 to 128 features and projection back to 64 |
| Sentiment readout | The 64-to-2 classifier |

Position embeddings, biases, activations, attention score and value products, layer
normalization, and pooling stay FP32. Attention still uses softmax, and the
feed-forward network still applies ReLU between its two projections.

## FP32 initialization and fine-tuning

The trainer copies the learned FP32 embeddings, projection weights and biases,
normalization parameters, and classifier from `streamlit_app/checkpoints/fp32.pt`.
It splits the fused FP32 attention input projection into Q, K, and V. It also
multiplies the latent token weights by 0.1 to let them change sign more readily.
Their initial forward values are the signs of the original FP32 table.
The token lookup and each binary linear layer use `+1` or `-1` during the
forward pass. The padding ID returns a zero vector. A clipped straight-through
estimator passes gradients to latent FP32 weights whose magnitude is at most 1. The trainer
minimizes supervised cross-entropy on the labeled GLUE SST-2 sentiment examples.
AdamW updates the latent weights alongside the other trainable parameters,
and the trainer clips the latent binary weights to `[-1, 1]` after each step.

The export stores eight token signs per byte and decodes only the rows selected
by the input. Linear tensors are saved in FP32 and PyTorch passes their signs
to `F.linear` in forward. The deployment estimate assumes a packed binary
linear implementation.

## Train and evaluate

From the repository root, with the training dependencies installed, run the BNN
trainer and regenerate the Streamlit comparison report.

```bash
python -m pip install -r FP-32/requirements.txt -r streamlit_app/requirements.txt
OMP_NUM_THREADS=4 python -m BNN.Train --device cpu --epochs 12 --learning-rate 0.0002
python -m streamlit_app.evaluate_checkpoints
```

The trainer selects the epoch with the lowest validation loss, evaluates
that checkpoint on the held-out labeled test set, and writes
`streamlit_app/checkpoints/bnn.pt` and `bnn_metrics.json`. The checkpoint records
the source FP32 digest, token format, binary layer names, and the initial and
final validation metrics. Earlier checkpoints with FP32 token tables and a
Q/K/V-only binary configuration still load.

## Measured results

The shipped run fine-tuned from epoch 5 of the FP32 checkpoint on all 60,614
training examples. It used 12 epochs, seed 42, batch size 64, and a learning
rate of 0.0002 on an Apple arm64 CPU with four PyTorch threads. Fine-tuning
took about 104 seconds, including initial and per-epoch validation. Epoch 12
had the lowest validation loss and was exported for the held-out test.

| Check | Examples | Loss | Accuracy |
| --- | ---: | ---: | ---: |
| Validation with binary embeddings before fine-tuning | 6,735 | 6.2851 | 60.62% |
| Selected export validation | 6,735 | 0.3530 | 84.59% |
| Held-out labeled test | 872 | 0.4338 | 80.39% |

The preceding seven-linear-layer checkpoint used an FP32 token table and
scored 80.62% validation accuracy and 75.80% on the same test split.
[Run metrics](../streamlit_app/checkpoints/bnn_metrics.json) ·
[Shared validation report](../streamlit_app/checkpoints/validation_metrics.json)

## Deployment estimates

The shipped token table uses **48,000 bytes (46.9 KiB)**, down 96.9% from
its FP32 size. The deployment estimate is **63,128 bytes (61.6 KiB)**. It
counts one bit for each of the 384,000 token values and 32,896 binary linear
weights, plus four bytes for each remaining parameter. The serialized model
state is 192.5 KiB because its linear tensors are stored in FP32. These
figures exclude vocabulary and runtime buffers.

For a four-token input, the forward estimate covers 10,559,488 bit operations
for linear and attention arithmetic. Under the same accounting, INT8 uses
14,757,888. This estimate excludes embedding lookup and decoding.
The estimate varies with input length and uses benchmark operand widths for
dense multiply-accumulates. Streamlit displays the estimate, measured validation
accuracy, and parameter memory in **Apply and Analyze**. [Estimate methodology](../streamlit_app/README.md#validation-and-deployment-estimates)
