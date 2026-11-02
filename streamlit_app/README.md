# Streamlit application

Enter text in the **FP32** or **INT8** field and submit it to run the committed
sentiment checkpoints on CPU. The app displays the predicted class, confidence,
both class probabilities, and saved evaluation metrics. SNN and BNN fields show
their availability status until those models and checkpoints are implemented.

Use the sidebar to explore per-head attention weights, Q/K/V projection features,
and feedforward hidden activations after ReLU. Heatmaps exclude padding; labels
include token positions to preserve repeated words. Inputs use shared lowercase
tokenization and at most 32 tokens. Longer inputs display a truncation notice.

`inference.py` loads `checkpoints/fp32.pt`, `checkpoints/int8.pt`, and the shared
`data/vocabulary.json` relative to the source files. It validates model settings,
class labels, and vocabulary compatibility before returning predictions. The
existing checkpoints use Windows line-ending hashes of the same committed
vocabulary; those hashes are supported. New checkpoints use a formatting-independent
mapping fingerprint. See the [preprocessing instructions](../data/README.md).

Models are cached with `st.cache_resource` and refreshed on the next submission
when the checkpoint or vocabulary file changes. Results and intermediate tensors
are stored per session, so changing views or heads does not rerun inference.
INT8 automatically selects a supported quantized CPU backend, including QNNPACK
on installations where the default engine is `none`.

## Run locally

From the project root, create and activate a virtual environment, install the
app dependencies, and start Streamlit:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

Open http://localhost:8501 if your browser does not open automatically.
Stop the app with **Ctrl+C** in the terminal.

The committed weights and vocabulary are sufficient for inference. SST-2 and
the `datasets` package are only needed for training/evaluation. If a checkpoint
is missing or incompatible, the app displays an error for that model while the
other model can still run. Restore its matching checkpoint and vocabulary to fix it.

For later runs, activate the existing environment and start the app:

```bash
source .venv/bin/activate
python -m streamlit run streamlit_app/app.py
```

## Verify

From the repository root, these checks use the committed weights without downloading data:

```bash
python -m unittest data.test_vocabulary_compatibility streamlit_app.test_inference streamlit_app.test_app -v
python -m unittest discover -s FP-32 -v
python -m unittest discover -s INT8 -v
```

The integration tests cover predictions, all heatmaps and both heads, view
persistence, empty submissions, unavailable models, and individual model errors.
