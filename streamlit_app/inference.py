"""Checkpoint loading and shared preprocessing for the Streamlit interface."""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import time
from typing import Any

import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import (
    DEFAULT_VOCABULARY_PATH, MAX_LENGTH, VOCAB_SIZE, Vocabulary, load_checkpoint_vocabulary,
)
from quantized_embeddings import PackedBinaryEmbedding, PackedInt8Embedding, token_embedding_storage_bytes
from training_metrics import model_statistics

from streamlit_app.metrics import (
    VALIDATION_REPORT, checkpoint_validation, deployment_parameter_bytes, forward_bit_operations,
)

CHECKPOINT_DIRECTORY = Path(__file__).resolve().parent / "checkpoints"
CHECKPOINT_FILENAMES = {
    "FP32": "fp32_finetuned.pt",
    "INT8": "int8.pt",
    "SNN": "snn.pt",
    "BNN": "bnn.pt",
}
SUPPORTED_MODELS = tuple(CHECKPOINT_FILENAMES)


def default_checkpoint_path(model_name: str) -> Path:
    return CHECKPOINT_DIRECTORY / CHECKPOINT_FILENAMES[model_name]


@dataclass
class LoadedModel:
    model: Any
    vocabulary: Vocabulary
    metadata: dict
    evaluation: dict

    def metrics_for(self, model_name: str, tokens: int, timesteps: int | None = None) -> dict:
        return {
            **self.evaluation,
            "forward_bit_operations": forward_bit_operations(
                model_name, self.metadata["model_config"], tokens, timesteps,
                binary_layers=self.model.binary_layers if model_name == "BNN" else (),
            ),
            "tokens": tokens,
            "timesteps": timesteps,
        }


@lru_cache(maxsize=3)
def model_module(model_name: str):
    """Load model files under distinct names without changing `from model` imports."""
    directory = {"FP32": "FP-32", "INT8": "INT8", "BNN": "BNN"}[model_name]
    name = f"ece425_{model_name.lower()}_model"
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / directory / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_metadata(metadata: dict) -> None:
    expected = {
        "vocab_size": VOCAB_SIZE, "max_length": MAX_LENGTH, "embed_dim": 64,
        "num_heads": 2, "ff_dim": 128, "num_layers": 1, "num_classes": 2,
    }
    config = metadata.get("model_config", {})
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Checkpoint {key} must be {value}; got {config.get(key)!r}.")
    labels = metadata.get("class_labels")
    if (
        not isinstance(labels, (list, tuple)) or len(labels) != 2
        or any(not isinstance(label, str) or not label for label in labels)
        or len(set(labels)) != 2
    ):
        raise ValueError("Checkpoint must provide two distinct class labels.")


def _with_checkpoint_metrics(model_name, model, vocabulary, metadata, checkpoint_path):
    evaluation = checkpoint_validation(Path(checkpoint_path), metadata)
    statistics = model_statistics(model)
    evaluation["parameter_count"] = statistics["parameter_count"]
    evaluation["deployment_bytes"] = deployment_parameter_bytes(
        model_name, model, metadata, storage_bytes=statistics["parameter_storage_bytes"],
    )
    embedding = model.token_embedding
    evaluation["token_embedding_bytes"] = token_embedding_storage_bytes(embedding)
    evaluation["token_embedding_precision"] = {
        PackedInt8Embedding: "INT8 + row scales",
        PackedBinaryEmbedding: "1-bit packed",
    }.get(type(embedding), "FP32")
    return LoadedModel(model.cpu().eval(), vocabulary, metadata, evaluation)


@st.cache_resource(show_spinner="Loading sentiment model…")
def _load_cached(
    model_name, checkpoint_path, checkpoint_revision, vocabulary_path, vocabulary_revision, validation_revision,
):
    if model_name == "SNN":
        from SNN.checkpoint import load_checkpoint

        model, vocabulary, metadata = load_checkpoint(checkpoint_path, vocabulary_path)
        return _with_checkpoint_metrics(model_name, model, vocabulary, metadata, checkpoint_path)
    module = model_module(model_name)
    if model_name == "INT8":
        model, metadata = module.load_int8_checkpoint(checkpoint_path)
        config = metadata.get("quantization_config", {})
        if config.get("method") != "post_training_dynamic" or config.get("weight_dtype") != "qint8":
            raise ValueError("INT8 checkpoint must use post-training dynamic qint8 quantization.")
    elif model_name == "BNN":
        model, metadata = module.load_bnn_checkpoint(checkpoint_path)
        config = metadata.get("binarization_config", {})
        if config.get("method") != "binaryconnect_ste":
            raise ValueError("BNN checkpoint must use BinaryConnect-style STE binarization.")
    else:
        metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_metadata(metadata)
        model = module.FP32SentimentTransformer(
            dropout=float(metadata["model_config"].get("dropout", 0.1))
        )
        model.load_state_dict(metadata["model_state_dict"], strict=True)
    validate_metadata(metadata)
    vocabulary = load_checkpoint_vocabulary(metadata, vocabulary_path)
    return _with_checkpoint_metrics(model_name, model, vocabulary, metadata, checkpoint_path)


def load_model(model_name, checkpoint_path=None, vocabulary_path=DEFAULT_VOCABULARY_PATH):
    """Reuse a loaded model until its checkpoint, vocabulary, or report changes."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"{model_name} inference is not available yet.")
    checkpoint_path = Path(checkpoint_path or default_checkpoint_path(model_name)).resolve()
    vocabulary_path = Path(vocabulary_path).resolve()
    checkpoint_stat = checkpoint_path.stat()
    vocabulary_stat = vocabulary_path.stat()
    try:
        validation_revision = checkpoint_path.with_name(VALIDATION_REPORT).stat().st_mtime_ns
    except OSError:
        validation_revision = None
    return _load_cached(
        model_name, str(checkpoint_path), (checkpoint_stat.st_mtime_ns, checkpoint_stat.st_size),
        str(vocabulary_path), (vocabulary_stat.st_mtime_ns, vocabulary_stat.st_size), validation_revision,
    )


def run_inference(model_name: str, text: str, *, checkpoint_path=None, settings=None) -> dict:
    """Encode with the training vocabulary and return detached prediction data."""
    if model_name == "SNN":
        return run_snn_inference(load_model(model_name, checkpoint_path), text, settings)
    loaded = load_model(model_name) if checkpoint_path is None else load_model(model_name, checkpoint_path)
    input_ids = loaded.vocabulary.batch_encode([text])
    tokens = loaded.vocabulary.tokenize(text)
    displayed_tokens = tokens[:MAX_LENGTH] or ["<unk>"]
    count = len(displayed_tokens)
    with torch.inference_mode():
        forward_started_ns = time.perf_counter_ns()
        outputs = loaded.model.forward_with_intermediates(input_ids)
        latency_ms = (time.perf_counter_ns() - forward_started_ns) / 1_000_000
        if hasattr(outputs, "as_dict"):
            outputs = outputs.as_dict()
    return {
        "logits": outputs["logits"][0].cpu(),
        "probabilities": outputs["probabilities"][0].cpu(),
        "prediction": int(outputs["prediction"].item()),
        "confidence": float(outputs["confidence"].item()),
        "class_labels": tuple(loaded.metadata["class_labels"]),
        "token_labels": [f"{index + 1}: {token}" for index, token in enumerate(displayed_tokens)],
        "truncated": len(tokens) > MAX_LENGTH,
        "forward_started_ns": forward_started_ns,
        "latency_ms": latency_ms,
        "evaluation": loaded.metrics_for(model_name, count),
        "attention_weights": outputs["attention_weights"][0, :, :count, :count].cpu(),
        "q": outputs["q"][0, :, :count, :].cpu(),
        "k": outputs["k"][0, :, :count, :].cpu(),
        "v": outputs["v"][0, :, :count, :].cpu(),
        "ffn_hidden": outputs["ffn_hidden"][0, :count, :].cpu(),
        "metrics": {
            key: loaded.metadata[key]
            for key in (
                "initial_validation_accuracy",
                "validation_accuracy",
                "test_accuracy",
                "state_size_ratio_vs_fp32",
                "estimated_deployment_size_ratio_vs_fp32",
                "binary_weight_fraction",
            )
            if loaded.metadata.get(key) is not None
        },
        "binary_weights": (
            {
                "q": outputs["binary_q_weights"].cpu(),
                "k": outputs["binary_k_weights"].cpu(),
                "v": outputs["binary_v_weights"].cpu(),
            }
            if model_name == "BNN"
            else None
        ),
        "binary_weight_stats": (
            {
                key: {
                    "positive_fraction": float((weight > 0).float().mean().item()),
                    "negative_fraction": float((weight < 0).float().mean().item()),
                }
                for key, weight in {
                    "q": outputs["binary_q_weights"],
                    "k": outputs["binary_k_weights"],
                    "v": outputs["binary_v_weights"],
                }.items()
            }
            if model_name == "BNN"
            else None
        ),
        "bnn_config": loaded.metadata.get("binarization_config") if model_name == "BNN" else None,
        "operation_type": loaded.metadata.get("operation_type"),
    }


def run_snn_inference(loaded: LoadedModel, text: str, settings=None) -> dict:
    """Run an instrumented forward on a private copy of a cached, trained SNN."""
    model = deepcopy(loaded.model)
    model.configure_neurons(settings or model.config.neurons)
    length = model.config.max_length
    vocabulary = loaded.vocabulary
    tokens = vocabulary.tokenize(text)
    displayed = tokens[:length] or ["<unk>"]
    ids = vocabulary.batch_encode([text])[:, :len(displayed)].contiguous()
    with torch.inference_mode():
        forward_started_ns = time.perf_counter_ns()
        output = model.forward_with_intermediates(ids)
        latency_ms = (time.perf_counter_ns() - forward_started_ns) / 1_000_000
    logits = output["logits"][0]
    probabilities = logits.softmax(dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    return {
        "logits": logits,
        "probabilities": probabilities,
        "class_labels": tuple(loaded.metadata["class_labels"]),
        "confidence": float(confidence),
        "prediction": int(prediction),
        "token_labels": [f"{index}: {token}" for index, token in enumerate(displayed, 1)],
        "token_ids": ids[0].tolist(),
        "truncated": len(tokens) > length,
        "evaluation": loaded.metrics_for("SNN", len(displayed), model.neuron_settings.timesteps),
        "max_length": length,
        "forward_started_ns": forward_started_ns,
        "latency_ms": latency_ms,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trained_settings": model.config.neurons,
        "settings": model.neuron_settings,
        "spikes": {name: tensor[:, 0] for name, tensor in output["spikes"].items()},
        "membranes": {name: tensor[:, 0] for name, tensor in output["membranes"].items()},
        "attention": {name: tensor[:, 0] for name, tensor in output["attention"].items()},
        "stage_activity": output["stage_activity"],
        "spikes_per_timestep": output["spikes_per_timestep"],
        "temporal_probabilities": output["temporal_logits"][:, 0].softmax(dim=-1),
    }
