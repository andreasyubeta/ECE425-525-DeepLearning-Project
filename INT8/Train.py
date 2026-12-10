"""Fine-tune FP32-initialized INT8 embeddings and export the CPU model."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import tempfile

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
from model import (
    EMBED_DIM,
    FF_DIM,
    NUM_HEADS,
    build_float_from_fp32_checkpoint,
    export_int8,
)
from quantized_embeddings import Int8TrainingEmbedding, token_embedding_storage_bytes
from training_data import SST2Dataset
from training_metrics import EfficiencyLog, model_statistics

DEFAULT_FP32_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"
DEFAULT_INT8_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "int8.pt"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "int8_metrics.json"
BATCH_SIZE = 64
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4


def evaluate(model, data_loader, loss_function):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for input_ids, labels in data_loader:
            logits = model(input_ids)
            loss = loss_function(logits, labels)
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += labels.size(0)
    if not total_examples:
        raise ValueError("Evaluation requires a nonempty dataset.")
    return total_loss / total_examples, total_correct / total_examples


def serialized_bytes(value) -> int:
    buffer = BytesIO()
    torch.save(value, buffer)
    return buffer.tell()


def save_checkpoint(path, model, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        **metadata,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def convert(
    *,
    fp32_checkpoint=DEFAULT_FP32_CHECKPOINT,
    int8_checkpoint=DEFAULT_INT8_CHECKPOINT,
    metrics_path=DEFAULT_METRICS_PATH,
    batch_size=BATCH_SIZE,
    evaluate_data=True,
    epochs=0,
    learning_rate=LEARNING_RATE,
    seed=42,
    log_path=None,
):
    """Convert FP32 weights, optionally fine-tune, then export the checkpoint."""
    if batch_size < 1 or epochs < 0:
        raise ValueError("batch_size must be positive and epochs must be nonnegative.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if epochs and not evaluate_data:
        raise ValueError("Fine-tuning requires SST-2 training and validation data.")

    fp32_checkpoint = Path(fp32_checkpoint).resolve()
    int8_checkpoint = Path(int8_checkpoint).resolve()
    metrics_path = Path(metrics_path).resolve()
    with EfficiencyLog(
        "INT8", "fine_tuning" if epochs else "conversion", log_path=log_path,
        settings={"batch_size": batch_size, "evaluate_data": evaluate_data,
                  "epochs": epochs, "learning_rate": learning_rate, "seed": seed,
                  "source_fp32_checkpoint": str(fp32_checkpoint)},
        protected_paths=(fp32_checkpoint, int8_checkpoint, metrics_path, DEFAULT_VOCABULARY_PATH),
    ) as run:
        return _convert(
            fp32_checkpoint=fp32_checkpoint, int8_checkpoint=int8_checkpoint,
            metrics_path=metrics_path, batch_size=batch_size, evaluate_data=evaluate_data,
            epochs=epochs, learning_rate=learning_rate, seed=seed, run=run,
        )


def _convert(*, fp32_checkpoint, int8_checkpoint, metrics_path, batch_size, evaluate_data,
             epochs, learning_rate, seed, run):
    if not fp32_checkpoint.exists():
        raise FileNotFoundError(
            f"FP32 checkpoint not found at {fp32_checkpoint}. Train FP32 first."
        )

    torch.manual_seed(seed)
    with run.phase("conversion") as conversion:
        source_digest = hashlib.sha256(fp32_checkpoint.read_bytes()).hexdigest()
        model, source = build_float_from_fp32_checkpoint(fp32_checkpoint)
        if source.get("vocabulary_sha256"):
            load_checkpoint_vocabulary(source, DEFAULT_VOCABULARY_PATH)
        vocabulary_sha256 = vocabulary_fingerprint(DEFAULT_VOCABULARY_PATH)
        int8_model = export_int8(model)
        conversion["quantized_engine"] = torch.backends.quantized.engine

    metrics = {
        "validation_loss": None,
        "validation_accuracy": None,
        "test_loss": None,
        "test_accuracy": None,
    }

    if evaluate_data:
        with run.phase("data_preparation"):
            dataset, vocabulary = prepare_data(vocabulary_path=DEFAULT_VOCABULARY_PATH)
            loss_function = nn.CrossEntropyLoss()
            validation_loader = DataLoader(
                SST2Dataset(dataset["validation"], vocabulary), batch_size=batch_size
            )
            test_loader = DataLoader(SST2Dataset(dataset["test"], vocabulary), batch_size=batch_size)
            if epochs:
                train_loader = DataLoader(
                    SST2Dataset(dataset["train"], vocabulary), batch_size=batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(seed),
                )
        if epochs:
            with run.phase("fine_tuning", examples=epochs * len(train_loader.dataset)) as tuning:
                int8_model, training = _fine_tune(
                    model, int8_model, train_loader, validation_loader, loss_function,
                    epochs, learning_rate, run,
                )
            metrics.update(training)
            metrics["training_config"] = {
                "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                "seed": seed, "split_seed": 42, "val_fraction": 0.1,
                "train_examples": len(train_loader.dataset), "device": "cpu",
                "wall_seconds": tuning["wall_seconds"],
            }
        for split, loader in (("validation", validation_loader), ("test", test_loader)):
            with run.phase(split, examples=len(loader.dataset), batches=len(loader)) as evaluation:
                loss, accuracy = evaluate(int8_model, loader, loss_function)
                if not math.isfinite(loss) or not math.isfinite(accuracy):
                    raise RuntimeError(f"INT8 {split} metrics are nonfinite.")
                metrics[f"{split}_loss"], metrics[f"{split}_accuracy"] = loss, accuracy
                metrics[f"{split}_examples"] = len(loader.dataset)
                evaluation.update(loss=loss, accuracy=accuracy)

    statistics = model_statistics(int8_model)
    run.record("model", **statistics, quantized_engine=torch.backends.quantized.engine)
    fp32_state_bytes = serialized_bytes(source["model_state_dict"])
    int8_state_bytes = serialized_bytes(int8_model.state_dict())
    size_ratio = int8_state_bytes / fp32_state_bytes

    model_config = {
        "vocab_size": VOCAB_SIZE,
        "max_length": MAX_LENGTH,
        "embed_dim": EMBED_DIM,
        "num_heads": NUM_HEADS,
        "ff_dim": FF_DIM,
        "num_layers": 1,
        "num_classes": 2,
        "dropout": float(source.get("model_config", {}).get("dropout", 0.1)),
    }
    quantization_config = {
        "method": "post_training_dynamic",
        "weight_dtype": "qint8",
        "linear_layers": [
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "linear1",
            "linear2",
            "classifier",
        ],
        "floating_operations": [
            "position_embedding",
            "attention_score_matmul",
            "softmax",
            "layer_norm",
            "residual_add",
            "mean_pooling",
        ],
    }

    source_path = (
        fp32_checkpoint.relative_to(PROJECT_ROOT).as_posix()
        if fp32_checkpoint.is_relative_to(PROJECT_ROOT) else str(fp32_checkpoint)
    )
    metadata = {
        **metrics,
        "model_config": model_config,
        "quantization_config": quantization_config,
        "token_embedding_config": {
            "format": "int8_symmetric_per_row", "weight_bits": 8, "scale_dtype": "float32",
            "storage_bytes": token_embedding_storage_bytes(int8_model.token_embedding),
            "fine_tuning_method": "straight_through" if epochs else None,
        },
        "parameter_count": statistics["parameter_count"],
        "estimated_deployment_bytes": statistics["parameter_storage_bytes"],
        "estimated_deployment_size_ratio_vs_fp32": (
            statistics["parameter_storage_bytes"] / (4 * statistics["parameter_count"])
        ),
        "class_labels": source.get("class_labels", ["negative", "positive"]),
        "vocabulary_path": "data/vocabulary.json",
        "vocabulary_sha256": vocabulary_sha256,
        "source_fp32_checkpoint": source_path,
        "source_fp32_sha256": source_digest,
        "source_fp32_epoch": source.get("epoch"),
        "source_fp32_validation_accuracy": source.get("validation_accuracy"),
        "source_fp32_state_bytes": fp32_state_bytes,
        "int8_state_bytes": int8_state_bytes,
        "state_size_ratio_vs_fp32": size_ratio,
    }
    with run.phase("export"):
        save_checkpoint(int8_checkpoint, int8_model, **metadata)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    run.summary.update(
        **metrics, **statistics, conversion_seconds=conversion["wall_seconds"],
        checkpoint_path=str(int8_checkpoint), checkpoint_bytes=int8_checkpoint.stat().st_size,
        source_fp32_state_bytes=fp32_state_bytes, int8_state_bytes=int8_state_bytes,
        state_size_ratio_vs_fp32=size_ratio,
    )

    print(f"Source FP32 checkpoint: {fp32_checkpoint}")
    print(f"INT8 checkpoint: {int8_checkpoint}")
    if evaluate_data:
        print(
            f"INT8 validation | Loss: {metrics['validation_loss']:.4f} | "
            f"Accuracy: {metrics['validation_accuracy']:.2%}"
        )
        print(
            f"INT8 test       | Loss: {metrics['test_loss']:.4f} | "
            f"Accuracy: {metrics['test_accuracy']:.2%}"
        )
    print(
        f"Serialized model state: FP32 {fp32_state_bytes / 1024:.1f} KiB -> "
        f"INT8 {int8_state_bytes / 1024:.1f} KiB "
        f"({size_ratio:.1%} of FP32)"
    )
    print(f"Streamlit metrics JSON: {metrics_path}")
    return int8_checkpoint


def _fine_tune(model, initial_model, train_loader, validation_loader, loss_function,
               epochs, learning_rate, run):
    initial_loss, initial_accuracy = evaluate(initial_model, validation_loader, loss_function)
    print(f"Before fine-tuning | Val Loss: {initial_loss:.4f} | Val Accuracy: {initial_accuracy:.2%}", flush=True)
    model.token_embedding = Int8TrainingEmbedding.from_pretrained(
        model.token_embedding.weight.detach(), freeze=False, padding_idx=PAD_ID,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_loss = math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(ids), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        train_loss = total_loss / len(train_loader.dataset)
        exported = export_int8(model)
        validation_loss, validation_accuracy = evaluate(exported, validation_loader, loss_function)
        if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
            raise RuntimeError("INT8 fine-tuning produced a nonfinite loss.")
        run.record(
            "epoch", epoch=epoch, train_loss=train_loss,
            validation_loss=validation_loss, validation_accuracy=validation_accuracy,
        )
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | Val Accuracy: {validation_accuracy:.2%}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_model = exported
            best_epoch = epoch
            best_train_loss = train_loss
    return best_model, {
        "epoch": best_epoch, "train_loss": best_train_loss,
        "initial_validation_loss": initial_loss, "initial_validation_accuracy": initial_accuracy,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-checkpoint", default=DEFAULT_FP32_CHECKPOINT)
    parser.add_argument("--checkpoint", default=DEFAULT_INT8_CHECKPOINT)
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, help=f"Fine-tuning epochs (default: {NUM_EPOCHS}).")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-file", type=Path, help="Replace this efficiency JSONL file for the run.")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Only convert/export, without loading SST-2.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(
        fp32_checkpoint=args.fp32_checkpoint,
        int8_checkpoint=args.checkpoint,
        metrics_path=args.metrics,
        batch_size=args.batch_size,
        evaluate_data=not args.skip_evaluation,
        epochs=args.epochs if args.epochs is not None else (0 if args.skip_evaluation else NUM_EPOCHS),
        learning_rate=args.learning_rate,
        seed=args.seed,
        log_path=args.log_file,
    )
