"""Validation provenance and deployment estimates for the model comparison."""

import hashlib
import json
from pathlib import Path

from training_metrics import model_statistics

VALIDATION_REPORT = "validation_metrics.json"
FP32_MAC_BITS = 32 * 32 + 32
BINARY_FP32_MAC_BITS = 1 * 32 + 32


def checkpoint_validation(checkpoint_path: Path, metadata: dict) -> dict:
    """Use the shared validation measurement only for the evaluated checkpoint."""
    try:
        report = json.loads(checkpoint_path.with_name(VALIDATION_REPORT).read_text(encoding="utf-8"))
        entry = report["checkpoints"][checkpoint_path.name]
        examples = report["validation_examples"]
        correct = entry["validation_correct"]
        if (
            type(examples) is int and type(correct) is int and 0 < examples and 0 <= correct <= examples
            and hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == entry["sha256"]
        ):
            return {
                "validation_accuracy": correct / examples,
                "validation_examples": examples,
                "validation_source": "Shared SST-2 holdout",
            }
    except (OSError, ValueError, KeyError, TypeError):
        pass

    return {
        "validation_accuracy": metadata.get("validation_accuracy"),
        "validation_examples": metadata.get(
            "validation_examples", metadata.get("training_config", {}).get("validation_limit"),
        ),
        "validation_source": "Checkpoint",
    }


def deployment_parameter_bytes(model_name: str, model, metadata: dict, *, storage_bytes=None) -> int:
    """Count stored parameters under each variant's deployment precision."""
    if model_name == "BNN" and metadata.get("estimated_deployment_bytes") is not None:
        return int(metadata["estimated_deployment_bytes"])

    storage = model_statistics(model)["parameter_storage_bytes"] if storage_bytes is None else storage_bytes
    if model_name == "BNN":
        for name in model.binary_layers:
            weight = model.get_submodule(name).weight
            storage -= weight.numel() * weight.element_size() - (weight.numel() + 7) // 8
    return storage


def format_memory(size_bytes: int) -> str:
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes / 1024**2:.2f} MiB"


def forward_bit_operations(
    model_name: str, config: dict, tokens: int, timesteps: int | None = None, *, binary_layers=(),
) -> int:
    """Estimate the dense linear and attention arithmetic for one trimmed input.

    One multiply-accumulate costs operand_bits_left * operand_bits_right
    plus the accumulator width. Count the classifier once per forward.
    """
    dim = config["embed_dim"]
    heads = config["num_heads"]
    hidden = config["ff_dim"]
    layers = config["num_layers"]
    linear = tokens * (4 * dim**2 + 2 * dim * hidden)
    per_attention_matmul = tokens**2 * dim
    classifier_macs = dim * config.get("num_classes", 2)

    if model_name == "SNN":
        head_dim = dim // heads
        coactivation_bits = head_dim.bit_length()
        context_bits = (tokens * head_dim).bit_length()
        # Q @ Kᵀ accumulates bit products. The resulting counts then gate V spikes.
        attention = per_attention_matmul * (
            (1 * 1 + coactivation_bits) + (coactivation_bits * 1 + context_bits)
        )
        block = linear * BINARY_FP32_MAC_BITS + attention
        steps = timesteps if timesteps is not None else config["neurons"]["timesteps"]
        return layers * steps * block + (2 * classifier_macs) * FP32_MAC_BITS

    linear_mac_bits = 8 * 8 + 32 if model_name == "INT8" else FP32_MAC_BITS
    encoder = layers * (linear * linear_mac_bits + 2 * per_attention_matmul * FP32_MAC_BITS)
    classifier = classifier_macs * linear_mac_bits
    if model_name == "BNN":
        projection_macs = tokens * dim**2 * layers
        ffn_macs = tokens * dim * hidden * layers
        macs_by_layer = {
            "q_proj": projection_macs, "k_proj": projection_macs, "v_proj": projection_macs,
            "out_proj": projection_macs, "linear1": ffn_macs, "linear2": ffn_macs,
            "classifier": classifier_macs,
        }
        binary_macs = sum(macs_by_layer[name] for name in binary_layers)
        return encoder + classifier - binary_macs * (FP32_MAC_BITS - BINARY_FP32_MAC_BITS)
    return encoder + classifier
