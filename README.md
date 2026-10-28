# ECE425-525-DeepLearning-Project
An interactive Streamlit application for exploring hardware-friendly transformer
models for sentiment classification. FP32, INT8, SNN, and BNN share the same
SST-2 data splits, tokenizer, and vocabulary so their behavior can be compared.

The Streamlit application lives in [`streamlit_app/`](streamlit_app/README.md),
which includes setup and run instructions.

Shared SST-2 loading, splitting, and JSON vocabulary handling live in
[`data/preprocessing.py`](data/README.md). Prepare the data with
`python3 -m data.preprocessing` after installing `FP-32/requirements.txt`.

## Directory layout

Items marked **planned** describe the intended structure; those files have not
been implemented yet. The INT8, SNN, and BNN `model.py` files currently contain
dataset-loading stubs rather than model architectures.

```text
ECE425-525-DeepLearning-Project/
├── README.md
├── FP-32/
│   ├── model.py
│   ├── train.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── requirements.txt
│   └── README.md
├── INT8/
│   ├── model.py                 # Existing stub; architecture planned
│   ├── train.py                 # Planned: quantization preparation and export
│   ├── test_model.py            # Planned
│   ├── test_train.py            # Planned
│   ├── requirements.txt         # Planned
│   └── README.md                # Planned
├── SNN/
│   ├── model.py                 # Existing stub; architecture planned
│   ├── train.py                 # Planned: spiking-model training
│   ├── test_model.py            # Planned
│   ├── test_train.py            # Planned
│   ├── requirements.txt         # Planned
│   └── README.md                # Planned
├── BNN/
│   ├── model.py                 # Existing stub; architecture planned
│   ├── train.py                 # Planned: binary-weight training/fine-tuning
│   ├── test_model.py            # Planned
│   ├── test_train.py            # Planned
│   ├── requirements.txt         # Planned
│   ├── README.md                # Planned
│   └── BNN_Work                 # Existing empty work placeholder
├── data/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── load_sst2.py
│   ├── vocabulary.json
│   ├── test_preprocessing.py
│   └── README.md
└── streamlit_app/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    └── checkpoints/
        ├── fp32.pt              # Trained FP32 weights and metadata
        ├── int8.pt              # Planned
        ├── snn.pt               # Planned
        └── bnn.pt               # Planned
```

### Files within each model directory

Each model directory follows the same division of responsibilities. FP32 has
these files implemented; the corresponding files for the other variants are
planned, as marked above.

| File | Purpose |
| --- | --- |
| `model.py` | Define the architecture, layers, and forward pass. Accept token-ID tensors and return class scores. Import shared preprocessing constants as needed; importing the architecture should not load data or train a model. |
| `train.py` | Import the architecture and call `data.preprocessing.prepare_data()`. Create batches, optimize or prepare the model, validate it, and export its checkpoint for inference. |
| `test_model.py` | Check model outputs, input handling, precision, and model-specific operations. |
| `test_train.py` | Check training updates, checkpoint selection, saving, and restoration for inference. |
| `requirements.txt` | Declare dependencies needed to train and use that model. |
| `README.md` | Explain the variant, commands, settings, tests, and checkpoint format. |

The training workflow differs by model:

| Directory | Training/preparation workflow | Checkpoint |
| --- | --- | --- |
| `FP-32/` | Implemented: train the FP32 transformer with AdamW and save the epoch with the lowest validation loss. Defaults: 5 epochs, batch size 64, learning rate `3e-4`. | `streamlit_app/checkpoints/fp32.pt` |
| `INT8/` | Planned: start from trained FP32 weights and quantize the selected layers. Conversion, calibration, or additional training will depend on the quantization method chosen. | `streamlit_app/checkpoints/int8.pt` |
| `SNN/` | Planned: train the spiking architecture, including its neuron settings and simulation timesteps. | `streamlit_app/checkpoints/snn.pt` |
| `BNN/` | Planned: initialize suitable layers from FP32 weights and fine-tune the binary-weight architecture. | `streamlit_app/checkpoints/bnn.pt` |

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
| `streamlit_app/app.py` | Display separate FP32, INT8, SNN, and BNN input areas. Currently preview submitted text; comments identify where model loading and inference will be added. |
| `streamlit_app/checkpoints/` | Hold exported model checkpoints. `fp32.pt` exists; checkpoints for the other variants are planned. |
| `streamlit_app/requirements.txt` | Declare the app's current Streamlit dependency. Model inference dependencies will also be needed when inference is connected. |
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

Training writes the learned weights to disk; Streamlit will load those files
instead of running training. Loading and prediction are still to be implemented
in `app.py`. For each model, the app will:

1. Import its architecture and instantiate it with the settings used in training.
2. Read its checkpoint. FP32 supports
   `torch.load(checkpoint_path, map_location="cpu", weights_only=True)` followed
   by `model.load_state_dict(checkpoint["model_state_dict"])`.
3. Restore `Vocabulary.load()` from the shared JSON, keeping its mapping paired
   with the checkpoint. FP32 records a vocabulary SHA-256 checksum that can be
   checked before inference.
4. Cache the loaded resources using `@st.cache_resource` and call `model.eval()`.
   Refresh that cache when replacing a checkpoint after retraining.
5. Convert the corresponding text field to token IDs, run the model inside
   `torch.no_grad()`, and display the predicted sentiment. The class order is
   negative (0), positive (1).

Each checkpoint requires its matching architecture and preprocessing. FP32's
checkpoint contains `model_state_dict`, the selected epoch's metrics, model and
training settings, class labels, and vocabulary identification. INT8 loading
will also need its quantization configuration; SNN will need its neuron and
timestep settings plus state reset between inputs; BNN will need its binary
layer definitions. Their final checkpoint formats will follow their implementations.

## Running the implemented components

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r FP-32/requirements.txt -r streamlit_app/requirements.txt

# Optional: prepare the shared data/vocabulary without training.
python -m data.preprocessing

# Train FP32 and save the best checkpoint. This also prepares the data.
python FP-32/train.py

# Launch the current text-input application.
python -m streamlit run streamlit_app/app.py
```

The app is available at http://localhost:8501. FP32 training and checkpoint
saving are implemented; the app currently provides text previews while inference
integration is planned.

## Model architecture and plans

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

We plan to modify the conventional transformer by replacing linear layers with binary-weight layers. Starting with binarizing the weight matrices for the query, key, and value in the attention calculation.  

We plan to use a straight-through gradient estimator, so that the model can be trained using gradient-based optimization. 

We propose to initialize the BNN with weights from the conventional transformer and then tune with the binary-weight projections.  

We plan to retain the FP activations, normalizations, and softmax.  

SNN Transformer  

We plan to begin with conventional token embeddings, and then convert them into spiking activity  

Neurons will accumulate input over time and then produce a spike after reaching a threshold value.  

We plan to leverage the snnTorch library to implement the neurons 

Attention will use spike-based query, key, and value representations 

Instead of applying conventional softmax, the proposed strategy will be to calculate the token interactions from spike coincidences and aggregate the values. The model will process the inputs over simulation timesteps and then aggregate over time to find positive or negative sentiment prediction.  

We plan to start with 2 and then move to 4 timesteps after developing the functional model.  

WE will need to write a custom module to compute element-wise logical operations or binary matrix multiplications across sequence tokens over time.
