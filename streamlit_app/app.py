"""Text-input interfaces for the project's four sentiment models."""

import streamlit as st


st.set_page_config(page_title="ECE425-525 Text Input", layout="centered")

# TODO: MODEL PARAMETERS / CHECKPOINT LOADING
# Store trained checkpoints in streamlit_app/checkpoints/, for example:
#   FP32 -> fp32.pt (architecture in FP-32/model.py: FP32SentimentTransformer)
#   INT8 -> int8.pt (future quantized architecture in INT8/model.py)
#   SNN  -> snn.pt  (future spiking architecture in SNN/model.py)
#   BNN  -> bnn.pt  (future binary-weight architecture in BNN/model.py)
# Resolve paths relative to Path(__file__).resolve().parent, so loading also
# works when Streamlit is launched from a different working directory.
#
# Add a loader here, decorated with @st.cache_resource, to avoid reloading
# parameters on every interaction. Import torch and the model definitions there
# once inference is implemented, and add their dependencies to requirements.txt.
# Instantiate each model with the SAME architecture settings used in training
# (vocab_size=6000, max_length=32, embed_dim=64, num_heads=2, ff_dim=128 for FP32).
# Vocabulary size and sequence length come from data/preprocessing.py;
# FP32 architecture settings are defined in FP-32/model.py.
# Load a checkpoint saved by FP-32/train.py:
#   checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
#   model = FP32SentimentTransformer()
#   model.load_state_dict(checkpoint["model_state_dict"])
#   model.eval()
# Restore the saved vocabulary rather than fitting it on the entered text:
#   from data.preprocessing import DEFAULT_VOCABULARY_PATH, Vocabulary
#   vocabulary = Vocabulary.load(DEFAULT_VOCABULARY_PATH)
# Ensure the project root is on sys.path before importing data.preprocessing.
# Return the model and vocabulary from the cached loader.
# INT8 must recreate the same quantization configuration before restoring its
# quantized checkpoint; converting FP32 weights with .to(torch.int8) is not enough.
# SNN must also restore its neuron settings and simulation timestep count.
# BNN must use its binary-weight layers and the checkpoint format used in training.

MODEL_NAMES = ("FP32", "INT8", "SNN", "BNN")

st.title("ECE425-525 Deep Learning Project")
st.write("Enter text for any of the models and submit it to preview your input.")

with st.form("text_input_form"):
    columns = st.columns(2)
    model_inputs = {}
    for index, model_name in enumerate(MODEL_NAMES):
        with columns[index % 2]:
            model_inputs[model_name] = st.text_area(
                model_name,
                placeholder="Type a sentence or paragraph here...",
                key=f"{model_name.lower()}_text",
            )
    submitted = st.form_submit_button("Submit")

if submitted:
    if any(text.strip() for text in model_inputs.values()):
        for model_name, text in model_inputs.items():
            if not text.strip():
                continue

            st.subheader(f"{model_name} input")
            st.text(text)

            # TODO: MODEL INFERENCE
            # Use model_name to select that model's cached loader/checkpoint.
            # Encode this field's text using the saved training vocabulary and
            # the SAME tokenizer, padding, and truncation (32 tokens for FP32):
            #   input_ids = vocabulary.batch_encode([text])
            #   with torch.no_grad():
            #       probabilities = model(input_ids).softmax(dim=-1)
            # Display the predicted label and probability here; the current
            # FP32 class order is [negative, positive]. Keep input IDs on the
            # same device as the model. For SNN, reset neuron state for each new
            # input and aggregate outputs over its configured timesteps before
            # computing the prediction.
    else:
        st.warning("Please enter text for at least one model before submitting.")
