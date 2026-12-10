"""Fine-tune the binary-weight transformer from the trained FP32 checkpoint."""

from __future__ import annotations

import argparse
from copy import deepcopy
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import (
    DEFAULT_VOCABULARY_PATH, MAX_LENGTH, PAD_ID, VOCAB_SIZE, prepare_data,
    vocabulary_fingerprint, load_checkpoint_vocabulary,
)
from BNN.model import (
    EMBED_DIM, FF_DIM, NUM_HEADS, STE_CLIP_VALUE, BNNSentimentTransformer,
    BinaryTrainingEmbedding, build_bnn_from_fp32_checkpoint,
)
from quantized_embeddings import PackedBinaryEmbedding, token_embedding_storage_bytes
from training_data import SST2Dataset, save_checkpoint

DEFAULT_FP32_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"
DEFAULT_BNN_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "bnn.pt"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "bnn_metrics.json"
BATCH_SIZE = 64
NUM_EPOCHS = 12
LEARNING_RATE = 2e-4
EMBEDDING_LATENT_SCALE = 0.1


def evaluate(model, data_loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for input_ids, labels in data_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            total_loss += loss_function(logits, labels).item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += labels.size(0)
    if not total_examples:
        raise ValueError("Evaluation requires a nonempty dataset.")
    return total_loss / total_examples, total_correct / total_examples


def serialized_bytes(value) -> int:
    buffer = BytesIO()
    torch.save(value, buffer)
    return buffer.tell()


def deployment_memory_estimate(model: BNNSentimentTransformer) -> dict[str, int | float]:
    """Count one bit per deployed binary weight and four bytes per FP32 parameter."""
    binary_parameter_names = {f"{name}.weight" for name in model.binary_layers}
    if isinstance(model.token_embedding, BinaryTrainingEmbedding):
        binary_parameter_names.add("token_embedding.weight")
    total_params = 0
    binary_weight_count = 0
    nonbinary_count = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total_params += count
        if name in binary_parameter_names:
            binary_weight_count += count
        else:
            nonbinary_count += count
    fp32_reference_bytes = total_params * 4
    binary_weight_bytes = math.ceil(binary_weight_count / 8)
    estimated_deployment_bytes = nonbinary_count * 4 + binary_weight_bytes
    return {
        "parameter_count": total_params,
        "binary_weight_count": binary_weight_count,
        "binary_weight_fraction": binary_weight_count / total_params,
        "fp32_raw_parameter_bytes": fp32_reference_bytes,
        "packed_binary_weight_bytes": binary_weight_bytes,
        "estimated_deployment_bytes": estimated_deployment_bytes,
        "estimated_deployment_size_ratio_vs_fp32": estimated_deployment_bytes / fp32_reference_bytes,
    }


def train(
    *,
    fp32_checkpoint=DEFAULT_FP32_CHECKPOINT,
    bnn_checkpoint=DEFAULT_BNN_CHECKPOINT,
    metrics_path=DEFAULT_METRICS_PATH,
    epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    seed=42,
    device="auto",
):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    fp32_checkpoint = Path(fp32_checkpoint).resolve()
    if not fp32_checkpoint.exists():
        raise FileNotFoundError(f"FP32 checkpoint not found at {fp32_checkpoint}. Train FP32 first.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.manual_seed(seed)

    source_digest = hashlib.sha256(fp32_checkpoint.read_bytes()).hexdigest()
    model, source = build_bnn_from_fp32_checkpoint(fp32_checkpoint)
    source_path = (
        fp32_checkpoint.relative_to(PROJECT_ROOT).as_posix()
        if fp32_checkpoint.is_relative_to(PROJECT_ROOT) else str(fp32_checkpoint)
    )
    if source.get("vocabulary_sha256"):
        load_checkpoint_vocabulary(source, DEFAULT_VOCABULARY_PATH)
    dataset, vocabulary = prepare_data(vocabulary_path=DEFAULT_VOCABULARY_PATH)
    vocabulary_sha256 = vocabulary_fingerprint(DEFAULT_VOCABULARY_PATH)

    train_loader = DataLoader(
        SST2Dataset(dataset["train"], vocabulary), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(SST2Dataset(dataset["validation"], vocabulary), batch_size=batch_size)
    test_loader = DataLoader(SST2Dataset(dataset["test"], vocabulary), batch_size=batch_size)

    # Shrink the latent values to facilitate sign changes while preserving the
    # exact +/-1 rows obtained by converting the original FP32 embedding.
    model.token_embedding = BinaryTrainingEmbedding.from_pretrained(
        model.token_embedding.weight.detach() * EMBEDDING_LATENT_SCALE,
        freeze=False, padding_idx=PAD_ID,
    )
    model = model.to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    bnn_checkpoint = Path(bnn_checkpoint).resolve()
    metrics_path = Path(metrics_path).resolve()

    best_validation_loss = float("inf")
    print(f"Training examples: {len(train_loader.dataset)}", flush=True)
    print(f"Validation examples: {len(validation_loader.dataset)}", flush=True)
    print(f"Device: {device} | BNN checkpoint: {bnn_checkpoint}", flush=True)
    training_start = perf_counter()
    initial_loss, initial_accuracy = evaluate(model, validation_loader, loss_function, device)
    print(f"Before fine-tuning | Val Loss: {initial_loss:.4f} | Val Accuracy: {initial_accuracy:.2%}", flush=True)
    source_state_bytes = serialized_bytes(source["model_state_dict"])

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for input_ids, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            model.clamp_binary_parameters_()
            total_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)

        train_loss = total_loss / total_examples
        validation_loss, validation_accuracy = evaluate(model, validation_loader, loss_function, device)
        if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
            raise RuntimeError("BNN training produced a nonfinite loss.")
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | Val Accuracy: {validation_accuracy:.2%}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            memory = deployment_memory_estimate(model)
            training_state_bytes = serialized_bytes(model.state_dict())
            best_model = deepcopy(model).cpu().eval()
            best_model.token_embedding = PackedBinaryEmbedding.from_weight(best_model.token_embedding.weight)
            export_state_bytes = serialized_bytes(best_model.state_dict())
            metadata = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "validation_examples": len(validation_loader.dataset),
                "initial_validation_loss": initial_loss,
                "initial_validation_accuracy": initial_accuracy,
                "training_config": {
                    "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                    "seed": seed, "split_seed": 42, "val_fraction": 0.1,
                    "train_examples": len(train_loader.dataset), "device": str(device),
                },
                "test_loss": None,
                "test_accuracy": None,
                "model_config": {
                    "vocab_size": VOCAB_SIZE,
                    "max_length": MAX_LENGTH,
                    "embed_dim": EMBED_DIM,
                    "num_heads": NUM_HEADS,
                    "ff_dim": FF_DIM,
                    "num_layers": 1,
                    "num_classes": 2,
                    "dropout": float(source.get("model_config", {}).get("dropout", 0.1)),
                },
                "binarization_config": {
                    "method": "binaryconnect_ste",
                    "weight_values": [-1, 1],
                    "binary_layers": list(model.binary_layers),
                    "ste_clip_value": STE_CLIP_VALUE,
                    "binary_during_forward": True,
                    "latent_weight_dtype": "float32",
                    "floating_components": [
                        "position_embedding", "biases", "activations",
                        "attention_matmuls", "layer_norm", "softmax", "residual_add", "mean_pooling",
                    ],
                },
                "token_embedding_config": {
                    "format": "packed_binary_sign", "weight_bits": 1,
                    "storage_bytes": token_embedding_storage_bytes(best_model.token_embedding),
                    "fine_tuning_method": "clipped_straight_through",
                    "latent_initialization_scale": EMBEDDING_LATENT_SCALE,
                },
                "class_labels": source.get("class_labels", ["negative", "positive"]),
                "vocabulary_path": "data/vocabulary.json",
                "vocabulary_sha256": vocabulary_sha256,
                "source_fp32_checkpoint": source_path,
                "source_fp32_sha256": source_digest,
                "source_fp32_epoch": source.get("epoch"),
                "source_fp32_validation_accuracy": source.get("validation_accuracy"),
                "source_fp32_state_bytes": source_state_bytes,
                "training_state_bytes": training_state_bytes,
                "export_state_bytes": export_state_bytes,
                "state_size_ratio_vs_fp32": export_state_bytes / source_state_bytes,
                **memory,
                "operation_type": "binary token embeddings and seven linear layers; FP32 activations and attention",
            }
            print(f"Selected BNN epoch {epoch} so far.", flush=True)

    metadata["training_config"]["wall_seconds"] = perf_counter() - training_start
    best_model = best_model.to(device)
    test_loss, test_accuracy = evaluate(best_model, test_loader, loss_function, device)
    metadata.update(test_loss=test_loss, test_accuracy=test_accuracy, test_examples=len(test_loader.dataset))
    save_checkpoint(bnn_checkpoint, best_model, **metadata)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Best validation loss: {metadata['validation_loss']:.4f}")
    print(f"Best validation accuracy: {metadata['validation_accuracy']:.2%}")
    print(f"BNN test accuracy: {test_accuracy:.2%}")
    print(
        "Estimated deployment parameter storage: "
        f"{metadata['estimated_deployment_bytes'] / 1024:.1f} KiB "
        f"({metadata['estimated_deployment_size_ratio_vs_fp32']:.1%} of FP32 raw parameter bytes)"
    )
    print(f"Weights saved to: {bnn_checkpoint}")
    print(f"Metrics JSON: {metrics_path}")
    return bnn_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-checkpoint", default=DEFAULT_FP32_CHECKPOINT)
    parser.add_argument("--checkpoint", default=DEFAULT_BNN_CHECKPOINT)
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        fp32_checkpoint=args.fp32_checkpoint,
        bnn_checkpoint=args.checkpoint,
        metrics_path=args.metrics,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
    )
