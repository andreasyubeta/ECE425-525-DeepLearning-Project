# Streamlit application

A minimal app with four text areas labeled **FP32**, **INT8**, **SNN**, and
**BNN**, arranged in two columns with a shared Submit button. Enter text for any
of the models; submitting displays each nonempty input below the form. If all
fields are empty or whitespace-only, the app prompts you to enter text.

Model inference will be added later. Comments in `app.py` explain where to put
trained checkpoints, how to restore model parameters and the training vocabulary,
and where to connect each model's inference to its corresponding input.
The shared preprocessing module provides `Vocabulary.load()` to restore
`data/vocabulary.json` without downloading the training dataset; see the
[preprocessing instructions](../data/README.md).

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

For later runs, activate the existing environment and start the app:

```bash
source .venv/bin/activate
python -m streamlit run streamlit_app/app.py
```

The input widget uses Streamlit's
[`st.text_area`](https://docs.streamlit.io/develop/api-reference/widgets/st.text_area)
inside a [`st.form`](https://docs.streamlit.io/develop/api-reference/execution-flow/st.form).
