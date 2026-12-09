"""SNN checkpoint validation and restoration."""

from pathlib import Path

import snntorch as snn
import torch

from data.preprocessing import DEFAULT_VOCABULARY_PATH, load_checkpoint_vocabulary
from SNN.model import ModelConfig, NeuronSettings, SNNSentimentTransformer

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "streamlit_app" / "checkpoints" / "snn.pt"
CLASS_LABELS = ("negative", "positive")
CHECKPOINT_FORMAT = "snn-sst2-v1"


def load_checkpoint(path=DEFAULT_CHECKPOINT, vocabulary_path=DEFAULT_VOCABULARY_PATH):
    metadata = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(metadata, dict) or metadata.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Select a checkpoint produced by SNN.Train.")
    if metadata.get("class_labels") != list(CLASS_LABELS):
        raise ValueError("Expected checkpoint class labels negative and positive in that order.")
    if type(metadata.get("epoch")) is not int or metadata["epoch"] < 1:
        raise ValueError("The checkpoint must contain a completed training epoch.")
    vocabulary = load_checkpoint_vocabulary(metadata, vocabulary_path)
    config_data = dict(metadata["model_config"])
    config_data["neurons"] = NeuronSettings(**config_data["neurons"])
    config = ModelConfig(**config_data)
    if config.vocab_size != len(vocabulary.token_to_id):
        raise ValueError("SNN checkpoint vocabulary size differs from the saved mapping.")
    model = SNNSentimentTransformer(config)
    model.load_state_dict(metadata["model_state_dict"], strict=True)
    for neuron in model.modules():
        if isinstance(neuron, snn.Leaky):
            if (not torch.isclose(neuron.beta, neuron.beta.new_tensor(config.neurons.beta)) or
                    not torch.isclose(neuron.threshold, neuron.threshold.new_tensor(config.neurons.threshold))):
                raise ValueError("The saved neuron buffers differ from the checkpoint settings.")
    return model.eval(), vocabulary, metadata
