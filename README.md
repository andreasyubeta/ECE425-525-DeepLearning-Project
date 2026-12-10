# ECE425-525-DeepLearning-Project
An interactive Streamlit application for exploring hardware-friendly transformer
models for sentiment classification. FP32, INT8, SNN, and BNN share the same
SST-2 data splits, tokenizer, and vocabulary so their behavior can be compared.

The Streamlit application lives in [`streamlit_app/`](streamlit_app/README.md),
which includes setup and run instructions. The [SNN development report](SNN/README.md)
covers the spiking architecture, training, and measured SST-2 results.

Shared SST-2 loading, splitting, and JSON vocabulary handling live in
[`data/preprocessing.py`](data/README.md). Prepare the data with
`python3 -m data.preprocessing` after installing `FP-32/requirements.txt`.

## Directory layout

FP32, INT8, SNN, and BNN inference use their trained checkpoints.

```text
ECE425-525-DeepLearning-Project/
├── README.md
├── FP-32/
│   ├── model.py
│   ├── Train.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── requirements.txt
│   └── README.md
├── INT8/
│   ├── model.py                 # Explicit attention and dynamic INT8 quantization
│   ├── Train.py                 # FP32 conversion, evaluation, and export
│   ├── test_model.py
│   ├── test_train.py
│   ├── requirements.txt         # Planned
│   └── README.md
├── SNN/
│   ├── model.py                 # Temporal spiking sentiment Transformer
│   ├── Train.py                 # SST-2 training and activity logging
│   ├── checkpoint.py            # Validation and restoration
│   ├── evaluate.py              # SST-2 evaluation and neuron-setting sweeps
│   ├── test_model.py
│   ├── test_training.py
│   ├── requirements.txt
│   └── README.md
├── BNN/
│   ├── model.py                 # Binary weights in all seven linear layers
│   ├── Train.py                 # Fine-tune with a straight-through estimator
│   ├── test_model.py
│   ├── README.md
│   └── BNN_Work
├── data/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── load_sst2.py
│   ├── vocabulary.json
│   ├── test_preprocessing.py
│   ├── test_vocabulary_compatibility.py
│   └── README.md
└── streamlit_app/
    ├── app.py
    ├── sections/                # Scrollable learning path and model explorer
    ├── inference.py
    ├── snn_views.py
    ├── charts.py
    ├── test_snn.py
    ├── test_app.py
    ├── test_inference.py
    ├── requirements.txt
    ├── README.md
    └── checkpoints/
        ├── fp32.pt              # Trained FP32 weights and metadata
        ├── int8.pt              # Quantized INT8 weights and metadata
        ├── int8_metrics.json    # Exported evaluation and model-size metrics
        ├── snn.pt               # Trained SNN weights and metadata
        ├── bnn.pt               # Trained BNN weights and metadata
        └── bnn_metrics.json    # Exported evaluation and binary-weight metrics
```

### Files within each model directory

Each model directory follows the same division of responsibilities.
The tracked training entry points are `FP-32/Train.py`, `INT8/Train.py`,
`SNN/Train.py`, and `BNN/Train.py`.

| File | Purpose |
| --- | --- |
| `model.py` | Define the architecture, layers, and forward pass. Accept token-ID tensors and return class scores. Import shared preprocessing constants as needed; importing the architecture should not load data or train a model. |
| `train.py` | Import the architecture and call `data.preprocessing.prepare_data()`. Create batches, optimize or prepare the model, validate it, and export its checkpoint for inference. |
| `test_model.py` | Check model outputs, input handling, precision, and model-specific operations. |
| `test_train.py` | Check training updates, checkpoint selection, saving, and restoration for inference. |
| `requirements.txt` | Declare dependencies needed to train and use that model. |
| `README.md` | Explain the variant, commands, settings, tests, and checkpoint format. |

## Training and fine-tuning

The table describes the checkpoints shipped with Streamlit. The shared dataset
is GLUE SST-2. The full split has 60,614 training examples, 6,735 internal
validation examples, and 872 held-out labeled test examples. The SNN used
subsets of the training and internal validation splits.

| Model | How the checkpoint was produced | Epochs and elapsed time | Checkpoint |
| --- | --- | --- | --- |
| [FP32](FP-32/README.md#training-of-the-shipped-checkpoint) | Trained from scratch on all 60,614 training examples with AdamW and supervised cross-entropy. | 5 training epochs. Saved epoch 5. Elapsed time unavailable. | `fp32.pt` |
| [INT8](INT8/README.md#quantization-approach) | Converted the epoch-5 FP32 checkpoint using post-training dynamic quantization of all seven linear layers. | 0 additional training epochs. Conversion time unavailable. | `int8.pt` |
| [SNN](SNN/README.md#measured-cpu-results) | Trained from scratch on 12,000 training examples with AdamW and surrogate-gradient backpropagation through time. | 6 training epochs, about 194 seconds end to end on an Apple arm64 CPU. Saved epoch 3. | `snn.pt` |
| [BNN](BNN/README.md#measured-results) | Initialized from the epoch-5 FP32 checkpoint and fine-tuned on all 60,614 training examples with AdamW and a clipped straight-through estimator for all seven binary-weight layers. | 12 fine-tuning epochs, approximately 103 seconds end to end on an Apple arm64 CPU. Saved epoch 12. | `bnn.pt` |

Checkpoints are under `streamlit_app/checkpoints/`. See the model guides for
optimizer settings, validation selection, and timing details.

### Shared data and preprocessing

| File | Purpose |
| --- | --- |
| `data/__init__.py` | Make shared preprocessing available through the `data` Python package. |
| `data/preprocessing.py` | Load SST-2, make reproducible splits, define `Vocabulary`, and save/load its JSON mapping. `prepare_data()` returns the splits and shared vocabulary. |
| `data/load_sst2.py` | Keep the earlier loader import and standalone inspection command available; delegate loading to `preprocessing.py`. |
| `data/vocabulary.json` | Store the shared token-to-ID mapping: up to 6,000 entries, including padding ID 0 and unknown-token ID 1. Models and the app must use the exact mapping used during training. |
| `data/test_preprocessing.py` | Test reproducible splits, training-only vocabulary construction, JSON restoration, and protection against silently changing saved IDs. |
| `data/README.md` | Document preprocessing commands and the shared vocabulary API. |

With the default seed of 42, 90% of SST-2's original training set is used for
training and 10% for validation. The original labeled validation set becomes the
test set. Only training sentences contribute to the vocabulary. Every input is
lowercased, tokenized, and padded or truncated to 32 token IDs. Existing JSON
vocabularies are checked against the training split before being reused.

### Streamlit files and trained weights

| File/directory | Purpose |
| --- | --- |
| `streamlit_app/app.py` | Render the learning path and sentiment model explorer. |
| `streamlit_app/snn_views.py` | Display SNN neuron controls, activity charts, and temporal predictions. |
| `streamlit_app/inference.py` | Cache and validate checkpoints and vocabulary, run CPU inference, and expose tensors without padding. |
| `streamlit_app/checkpoints/` | Hold all four checkpoints, the shared validation report, and exported evaluation metrics. |
| `streamlit_app/requirements.txt` | Declare Streamlit, PyTorch, snnTorch, Altair, and pandas for inference and visualization. |
| `streamlit_app/README.md` | Explain installation and how to launch the application. |

The intended training-to-app workflow is:

```text
SST-2 → shared preprocessing → model's train.py → checkpoints/<model>.pt
                │                                       │
                └── vocabulary.json                     │
                         │                              │
User text → same Vocabulary → token IDs → architecture + saved weights
                                                   │
                                             sentiment result
```

Training writes the learned weights to disk; Streamlit loads those files for
FP32, INT8, SNN, and BNN. For each supported model, the app:

1. Import its architecture and instantiate it with the settings used in training.
2. Read its checkpoint. FP32 supports
   `torch.load(checkpoint_path, map_location="cpu", weights_only=True)` followed
   by `model.load_state_dict(checkpoint["model_state_dict"])`.
3. Verifies and restores the shared vocabulary using `load_checkpoint_vocabulary()`.
   It accepts the existing LF/CRLF byte hashes and new canonical mapping hashes.
4. Cache the loaded resources using `@st.cache_resource` and call `model.eval()`.
   File revisions automatically refresh that cache on the next submission.
5. Convert the corresponding text field to token IDs, run the model inside
   `torch.inference_mode()`, and display sentiment and intermediate tensors.
   Labels come from checkpoint metadata; the committed class order is negative (0), positive (1).

Each checkpoint requires its matching architecture and preprocessing. FP32's
checkpoint contains `model_state_dict`, the selected epoch's metrics, model and
training settings, class labels, and vocabulary identification. INT8 loading
restores its quantization configuration. SNN loading restores neuron settings
and simulation length, with membrane state initialized for each forward pass.

## Running the implemented components

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r FP-32/requirements.txt -r streamlit_app/requirements.txt

# Optional: prepare the shared data/vocabulary without training.
python -m data.preprocessing

# Train FP32 and save the best checkpoint. This also prepares the data.
python FP-32/Train.py

# Optional: regenerate INT8 from FP32 without downloading evaluation data.
python INT8/Train.py --skip-evaluation

# Train the spiking model on SST-2.
python -m SNN.Train

# Launch predictions and visualizations using the committed checkpoints.
python -m streamlit run streamlit_app/app.py
```

The app is available at http://localhost:8501. To run only the app with committed
checkpoints, install `streamlit_app/requirements.txt`; preparing SST-2 or retraining
is unnecessary. See the app README for offline verification commands.

## Training efficiency logs

FP32, INT8, and SNN write separate JSONL files under `logs/`. Each run replaces
that model's previous log. SNN logs firing rates and sparsity for each train and
validation epoch. Override the path with `--log-file PATH`. See [logging details](logs/README.md).

## Model architecture and plans

The initial project designs appear below. The implemented spiking architecture
and its settings are documented in the [SNN development report](SNN/README.md).

Using 1 layer, 2 heads, d_model=64, d_ff=128, max_len=32 architecture

We will develop four small transformer-based sentiment classification models using PyTorch. They will use the same text preprocessing and training dataset.  

 

Models will have: 

One transformer encoder layer  

Two attention heads 

An embedding dimension of 64 

Maximum input length of 32 tokens 

Vocabulary of roughly 6000 commonly occuring tokens 

A feedforward network  

A final sentiment classification layer  

 

 

Models: 

Conventional Transformer  

32-bit floating point weights and activations  

Implement token embeddings, positional embeddings, multi-head attention, normalization, feedforward, and output layer.  

8-Bit Quantized 

8-bit integer quantized version of the base 32-bit model.  

This will focus on the quantization of the linear layers while leaving floating point operations unchanged 

BNN Transformer

The BNN uses binary weights for Q, K, V, the attention output projection, both
feed-forward layers, and the classifier. It fine-tunes from the FP32 checkpoint
with a clipped straight-through estimator, while activations and biases remain
FP32. [BNN training and results](BNN/README.md)

SNN Transformer  

We plan to begin with conventional token embeddings, and then convert them into spiking activity  

Neurons will accumulate input over time and then produce a spike after reaching a threshold value.  

We plan to leverage the snnTorch library to implement the neurons 
