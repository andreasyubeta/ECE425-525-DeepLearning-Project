# Efficient Transformers Explorer

An interactive Visual AI application for comparing conventional and hardware-friendly transformer models for sentiment classification.

**Team:** Noah Monroe, Andreas Yubeta, and Aidan Deogracias  
**Course:** ECE 425/525  
**Instructor:** Jyotikrishna Dass  
**University of Arizona**

### Links

- **Live Application:** https://efficienttransformerexplorer.streamlit.app/
- **Source Code:** https://github.com/andreasyubeta/ECE425-525-DeepLearning-Project
- **Demo Video:** TODO: Add final demonstration video link

---

## Project Overview

The **Efficient Transformers Explorer** is a Streamlit application designed to make the tradeoffs between conventional and hardware-friendly neural networks easier to understand.

The project compares four transformer-based sentiment classifiers on the SST-2 dataset:

- **FP32** — standard 32-bit floating-point transformer
- **INT8** — transformer with an 8-bit quantized token embedding table and dynamically quantized linear layers
- **BNN** — Binary Neural Network using packed 1-bit token embeddings and binary linear weights
- **SNN** — Spiking Neural Network using leaky integrate-and-fire neurons and temporal spike-based computation

All four variants use the same SST-2 preprocessing, tokenizer, vocabulary, and sentiment-classification task so that users can compare their behavior under consistent inputs.

The goal is not simply to determine which model has the highest accuracy. Instead, the application allows users to explore the tradeoffs between:

- prediction accuracy
- prediction confidence
- parameter memory
- estimated bit operations
- internal transformer representations
- attention behavior
- numerical precision
- spiking activity
- CPU inference behavior

---

## Interface

The application is organized as a learning path with four sections:

1. **Introduction**  
   Introduces the dataset, model pipeline, and purpose of the project.

2. **Remember and Understand**  
   Explains FP32, quantization, binary weights, transformers, and spiking neurons using interactive examples and quizzes.

3. **Apply and Analyze**  
   Allows the user to enter a sentence and compare FP32, INT8, BNN, and SNN predictions, confidence, attention, internal features, and computation estimates.

4. **Evaluate and Create**  
   Allows users to compare models under memory, energy, and throughput constraints and explore which architecture best satisfies a given deployment scenario.

### Screenshot

Add the final annotated interface image to the repository, for example:

```text
docs/combined.png
```

Then display it here with:

```markdown
![Efficient Transformers Explorer interface](docs/combined.png)
```

---

## Final Model Results

All four final checkpoints were evaluated on the same **6,735-example SST-2 validation holdout**.

| Model | Validation Accuracy | Estimated Parameter Memory | Main Representation |
| --- | ---: | ---: | --- |
| FP32 | **82.41%** | **1.60 MiB** | FP32 |
| INT8 | **82.32%** | **441.3 KiB** | INT8 embeddings and linear weights |
| BNN | **84.59%** | **61.6 KiB** | 1-bit embeddings and binary weights |
| SNN | **82.00%** | **1.73 MiB** | FP32 parameters with spike-based activity |

These values describe the final checkpoints included with the application. The models do not all use identical training procedures or architectures, so the accuracy results should not be interpreted as proving that one numerical representation is inherently more accurate than another.

The memory and bit-operation values shown in the application are analytical deployment estimates rather than direct measurements of energy consumption on specialized hardware.

---

## Shared Data and Preprocessing

The project uses the **SST-2 sentiment-classification dataset from GLUE**.

The shared data pipeline produces:

- **60,614 training examples**
- **6,735 internal validation examples**
- **872 held-out labeled test examples**

The default random seed is:

```text
42
```

The vocabulary contains up to:

```text
6,000 tokens
```

Inputs are:

- converted to lowercase
- tokenized using the shared vocabulary
- padded or truncated to a maximum of **32 tokens**

Special vocabulary IDs include:

```text
<pad> = 0
<unk> = 1
```

Only training sentences are used to construct the vocabulary.

The shared vocabulary is stored in:

```text
data/vocabulary.json
```

---

## Model Architecture

### FP32, INT8, and BNN

These three variants use the same basic transformer architecture:

| Setting | Value |
| --- | ---: |
| Vocabulary size | 6,000 |
| Maximum sequence length | 32 |
| Embedding dimension | 64 |
| Attention heads | 2 |
| Features per head | 32 |
| Encoder layers | 1 |
| Feed-forward hidden dimension | 128 |
| Output classes | 2 |
| Dropout | 0.1 |

The transformer uses standard scaled dot-product attention:

```text
Q = XWQ
K = XWK
V = XWV
Attention = softmax(QKᵀ / √dk)
```

The feed-forward network expands each token representation from:

```text
64 → 128 → 64
```

The final output is pooled and classified into:

```text
Negative
Positive
```

### INT8

The INT8 model begins from the trained FP32 model.

It uses:

- symmetric per-row INT8 quantization for the token embedding table
- dynamic INT8 quantization for seven linear layers:
  - query projection
  - key projection
  - value projection
  - attention output projection
  - first feed-forward layer
  - second feed-forward layer
  - classifier

Position embeddings, normalization, residual operations, softmax, and other nonlinear operations remain floating point.

### BNN

The BNN also begins from the FP32 checkpoint.

During inference it uses:

- packed 1-bit token embeddings
- binary weights in the same seven major linear layers

Binary weights are represented as:

```text
-1 or +1
```

Training retains latent FP32 parameters and uses a **Straight-Through Estimator (STE)** so gradients can pass through the binary sign operation.

Activations, biases, position embeddings, normalization, residual operations, softmax, and attention arithmetic remain floating point.

### SNN

The SNN is a separate spiking transformer architecture.

Its main settings include:

| Setting | Value |
| --- | ---: |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Features per head | 16 |
| Encoder blocks | 2 |
| Feed-forward hidden dimension | 128 |
| Trained timesteps | 4 |
| Firing threshold | 1.0 |
| Membrane decay | 0.90 |

The SNN uses leaky integrate-and-fire neurons and surrogate-gradient training.

The application allows users to interactively modify:

- simulation timesteps
- firing threshold
- membrane decay

and inspect how those changes affect spiking activity and predictions.

---

## Training Summary

| Model | Training Method | Batch Size | Epochs |
| --- | --- | ---: | ---: |
| FP32 | AdamW fine-tuning | 64 | 3 additional |
| INT8 | Fine-tuning from FP32 with quantized embedding forward pass | 64 | 3 |
| BNN | Fine-tuning from FP32 using binary weights and STE | 64 | 12 |
| SNN | Trained from scratch with surrogate-gradient BPTT | 32 | 6 |

The SNN was trained using a subset of **12,000 training examples** because temporal spiking simulation is more computationally expensive.

Model-specific training details are available in:

```text
FP-32/README.md
INT8/README.md
BNN/README.md
SNN/README.md
```

---

## Repository Structure

```text
ECE425-525-DeepLearning-Project/
│
├── FP-32/
│   ├── model.py
│   ├── Train.py
│   ├── test_model.py
│   └── README.md
│
├── INT8/
│   ├── model.py
│   ├── Train.py
│   ├── test_model.py
│   └── README.md
│
├── BNN/
│   ├── model.py
│   ├── Train.py
│   ├── test_model.py
│   └── README.md
│
├── SNN/
│   ├── model.py
│   ├── Train.py
│   ├── evaluate.py
│   ├── test_model.py
│   └── README.md
│
├── data/
│   ├── preprocessing.py
│   ├── load_sst2.py
│   ├── vocabulary.json
│   └── README.md
│
├── streamlit_app/
│   ├── app.py
│   ├── inference.py
│   ├── metrics.py
│   ├── charts.py
│   ├── snn_views.py
│   ├── sections/
│   ├── checkpoints/
│   ├── requirements.txt
│   └── README.md
│
├── quantized_embeddings.py
├── training_data.py
├── training_metrics.py
└── README.md
```

---

## Checkpoints

The checkpoints used by the live application are stored in:

```text
streamlit_app/checkpoints/
```

The primary files are:

```text
fp32_finetuned.pt
int8.pt
bnn.pt
snn.pt
```

The original:

```text
fp32.pt
```

is also retained as the source checkpoint used for INT8 and BNN fine-tuning.

---

## Running the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/andreasyubeta/ECE425-525-DeepLearning-Project.git
cd ECE425-525-DeepLearning-Project
```

### 2. Create a virtual environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install application dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r streamlit_app/requirements.txt
```

The Streamlit application requires:

- Streamlit
- PyTorch
- Altair
- pandas
- Jinja2
- snnTorch

### 4. Launch the application

From the project root:

```bash
python -m streamlit run streamlit_app/app.py
```

If the browser does not open automatically, visit:

```text
http://localhost:8501
```

The committed checkpoints are included with the repository, so **retraining the models is not required to run the application**.

---

## Running the Tests

From the project root:

```bash
python -m unittest data.test_vocabulary_compatibility streamlit_app.test_inference streamlit_app.test_app streamlit_app.test_snn streamlit_app.test_metrics -v
```

Model-specific tests can also be run with:

```bash
python -m unittest discover -s FP-32 -v
python -m unittest discover -s INT8 -v
python -m unittest discover -s BNN -v
```

---

## Regenerating the Shared Validation Report

With the required dependencies installed:

```bash
python -m streamlit_app.evaluate_checkpoints
```

This evaluates the shipped checkpoints using the shared SST-2 validation pipeline.

---

## Training the Models

Retraining is not required to use the application. If desired, models can be trained or fine-tuned from the project root.

### FP32

```bash
python FP-32/Train.py
```

### INT8

```bash
python INT8/Train.py
```

### BNN

```bash
python -m BNN.Train
```

### SNN

```bash
python -m SNN.Train
```

Additional training dependencies may be required. Refer to the README and `requirements.txt` file inside each model directory.

---

## Understanding the Hardware Estimates

The application reports several deployment-oriented metrics.

### Parameter Memory

Estimated memory required to store model parameters.

Examples from the final checkpoints:

```text
FP32: 1.60 MiB
INT8: 441.3 KiB
BNN: 61.6 KiB
SNN: 1.73 MiB
```

These values do not include all runtime memory, framework overhead, activations, tokenizer storage, or other software costs.

### Forward Bit Operations

The application estimates the bit-level cost of dense linear and attention operations for the submitted input.

These are analytical estimates and **not direct measurements of hardware energy consumption**.

### CPU Forward Time

The application also displays CPU inference time for individual runs.

These measurements depend on the host machine and should not be interpreted as universal performance benchmarks.

This is especially important for the SNN. Sparse spiking computation can offer advantages on specialized event-driven or neuromorphic hardware, while this project executes the SNN using dense PyTorch operations on a conventional CPU.

---

## Key Takeaway

The project demonstrates that **hardware efficiency is not a single metric**.

INT8, binary representations, and spiking computation reduce or alter different parts of the model:

- INT8 provides moderate compression while preserving FP32-like behavior.
- BNN provides aggressive parameter compression using binary embeddings and weights.
- SNN introduces sparse, temporal neural activity but does not automatically reduce parameter memory or CPU execution time.
- FP32 provides the conventional full-precision baseline.

Similar classification accuracy can therefore hide substantial differences in memory, numerical representation, computation, and internal model behavior.

---

## Third-Party Libraries and Data

This project uses:

- **PyTorch** — model definition, training, and inference
- **Streamlit** — interactive web application
- **Altair** — interactive charts and visualizations
- **pandas** — data handling
- **snnTorch** — spiking-neural-network components
- **Hugging Face Datasets** — SST-2 dataset access
- **GLUE / SST-2** — sentiment-classification dataset

The project builds on transformer attention concepts introduced in *Attention Is All You Need*, binary-weight training concepts from *BinaryConnect*, and surrogate-gradient approaches for training spiking neural networks.

---

## Acknowledgments

Developed for the University of Arizona ECE 425/525 course.
We acknowledge the use of ChatGPT and Claude as AI-assisted tools for brainstorming, debugging support, writing refinement, and project development.
Instructor: Jyotikrishna Dass


Developed for the University of Arizona ECE 425/525 course.

Instructor: **Jyotikrishna Dass**
