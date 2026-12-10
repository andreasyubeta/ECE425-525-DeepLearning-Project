# Binary-weight Transformer for SST-2

The shipped BNN starts from the trained FP32 SST-2 checkpoint and uses binary
weights in all seven linear layers.

| Part | Binary-weight layers |
| --- | --- |
| Self-attention | Query, key, value, and attention output projections |
| Feed-forward network | Expansion from 64 to 128 features and projection back to 64 |
| Sentiment readout | The 64-to-2 classifier |

Embeddings, biases, activations, attention score and value products, layer
normalization, and pooling stay FP32. Attention still uses softmax, and the
feed-forward network still applies ReLU between its two projections.

## FP32 initialization and fine-tuning

The trainer copies the learned FP32 embeddings, projection weights and biases,
normalization parameters, and classifier from `streamlit_app/checkpoints/fp32.pt`.
It splits the fused FP32 attention input projection into Q, K, and V. For each
binary layer, `BinaryLinear` presents its FP32 weights as `+1` or `-1` during
the forward pass. A clipped straight-through estimator passes the gradient to
the latent FP32 weights when their magnitude is at most 1. The trainer
minimizes supervised cross-entropy on the labeled GLUE SST-2 sentiment examples.
AdamW updates the latent weights alongside the other trainable parameters,
and the trainer clips the latent binary-layer weights to `[-1, 1]` after each step.

The PyTorch implementation calls `F.linear` with FP32 tensors containing only
the two signs as weights. The deployable packed format is a storage and
arithmetic estimate. A kernel that consumes packed weights directly could
use the signs to add or subtract the FP32 activations.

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
the source FP32 digest, the binary layer names, and the initial and final
validation metrics. The loader also reconstructs the earlier Q/K/V-only
architecture when loading a checkpoint that declares that scope.

## Measured results

Both trials fine-tuned from epoch 5 of the same FP32 checkpoint on all 60,614
examples in the shared GLUE SST-2 training split. Each epoch used the 6,735-example
internal validation split for checkpoint selection. The selected checkpoint was
then evaluated on the 872 held-out labeled examples.

The shipped run used 12 epochs, seed 42, batch size 64, and a learning rate of
0.0002 on an Apple arm64 CPU with four PyTorch threads. It took approximately
103 seconds end to end, estimated from the launch and final metrics-file
timestamps. That interval includes data preparation, validation, held-out
evaluation, and checkpoint export. The initial five-epoch trial used learning
rate 0.0001 and took about 46 seconds by the same method. Epoch 12 of the longer
run had the lowest validation loss across the two trials.

| Check | Examples | Loss | Accuracy |
| --- | ---: | ---: | ---: |
| Validation after taking signs, before fine-tuning | 6,735 | 5.7468 | 64.19% |
| Validation after fine-tuning | 6,735 | 0.4139 | 80.62% |
| Held-out labeled test | 872 | 0.4946 | 75.80% |

The previous Q/K/V-only checkpoint reached 80.01% validation accuracy and
76.61% held-out test accuracy on the same splits.

## Deployment estimates

The packed parameter estimate is 1,551,128 bytes (1.48 MiB). It uses one bit
for each of the 32,896 binary weights and four bytes for each remaining
parameter. The training checkpoint stores the latent FP32 weights.

For a four-token input, the forward estimate covers 10,559,488 bit operations
for linear and attention arithmetic. That compares with 14,757,888 for INT8
and 91,951,104 for the earlier Q/K/V-only BNN under the same accounting.
The estimate varies with input length and uses benchmark operand widths for
dense multiply-accumulates. Streamlit displays the estimate, measured validation
accuracy, and parameter memory in **Apply and Analyze**. [Estimate methodology](../streamlit_app/README.md#validation-and-deployment-estimates)
