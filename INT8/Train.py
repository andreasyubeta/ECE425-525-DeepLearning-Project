"""Convert the trained FP32 sentiment model to INT8 and evaluate/export it."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import (
    DEFAULT_VOCABULARY_PATH, MAX_LENGTH, VOCAB_SIZE, prepare_data,
    vocabulary_fingerprint, load_checkpoint_vocabulary,
)
from model import (
    EMBED_DIM,
    FF_DIM,
    NUM_HEADS,
    INT8SentimentTransformer,
    build_int8_from_fp32_checkpoint,
)
from training_metrics import EfficiencyLog, model_statistics

DEFAULT_FP32_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"
DEFAULT_INT8_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "int8.pt"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "int8_metrics.json"
BATCH_SIZE = 64


class SST2Dataset(Dataset):
    def __init__(self, split, vocabulary):
        self.input_ids = vocabulary.batch_encode(split["sentence"])
        self.labels = torch.tensor(split["label"], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.input_ids[index], self.labels[index]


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
    log_path=None,
):
    """Quantize FP32 weights, optionally evaluate SST-2, then export checkpoint."""
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    fp32_checkpoint = Path(fp32_checkpoint).resolve()
    int8_checkpoint = Path(int8_checkpoint).resolve()
    metrics_path = Path(metrics_path).resolve()
    with EfficiencyLog(
        "INT8", "conversion", log_path=log_path,
        settings={"batch_size": batch_size, "evaluate_data": evaluate_data,
                  "source_fp32_checkpoint": str(fp32_checkpoint)},
        protected_paths=(fp32_checkpoint, int8_checkpoint, metrics_path, DEFAULT_VOCABULARY_PATH),
    ) as run:
        return _convert(
            fp32_checkpoint=fp32_checkpoint, int8_checkpoint=int8_checkpoint,
            metrics_path=metrics_path, batch_size=batch_size, evaluate_data=evaluate_data, run=run,
        )


def _convert(*, fp32_checkpoint, int8_checkpoint, metrics_path, batch_size, evaluate_data, run):
    if not fp32_checkpoint.exists():
        raise FileNotFoundError(
            f"FP32 checkpoint not found at {fp32_checkpoint}. Train FP32 first."
        )

    with run.phase("conversion") as conversion:
        int8_model, source = build_int8_from_fp32_checkpoint(fp32_checkpoint)
        if source.get("vocabulary_sha256"):
            load_checkpoint_vocabulary(source, DEFAULT_VOCABULARY_PATH)
        vocabulary_sha256 = vocabulary_fingerprint(DEFAULT_VOCABULARY_PATH)
        conversion["quantized_engine"] = torch.backends.quantized.engine
    statistics = model_statistics(int8_model)
    run.record("model", **statistics, quantized_engine=torch.backends.quantized.engine)

    metrics = {
        "validation_loss": None,
        "validation_accuracy": None,
        "test_loss": None,
        "test_accuracy": None,
    }

    if evaluate_data:
        with run.phase("data_preparation"):
            dataset, vocabulary = prepare_data()
            loss_function = nn.CrossEntropyLoss()
            validation_loader = DataLoader(
                SST2Dataset(dataset["validation"], vocabulary), batch_size=batch_size
            )
            test_loader = DataLoader(SST2Dataset(dataset["test"], vocabulary), batch_size=batch_size)
        for split, loader in (("validation", validation_loader), ("test", test_loader)):
            with run.phase(split, examples=len(loader.dataset), batches=len(loader)) as evaluation:
                loss, accuracy = evaluate(int8_model, loader, loss_function)
                if not math.isfinite(loss) or not math.isfinite(accuracy):
                    raise RuntimeError(f"INT8 {split} metrics are nonfinite.")
                metrics[f"{split}_loss"], metrics[f"{split}_accuracy"] = loss, accuracy
                evaluation.update(loss=loss, accuracy=accuracy)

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
            "token_embedding",
            "position_embedding",
            "attention_score_matmul",
            "softmax",
            "layer_norm",
            "residual_add",
            "mean_pooling",
        ],
    }

    metadata = {
        **metrics,
        "model_config": model_config,
        "quantization_config": quantization_config,
        "class_labels": source.get("class_labels", ["negative", "positive"]),
        "vocabulary_path": "data/vocabulary.json",
        "vocabulary_sha256": vocabulary_sha256,
        "source_fp32_checkpoint": str(fp32_checkpoint),
        "source_fp32_epoch": source.get("epoch"),
        "source_fp32_validation_accuracy": source.get("validation_accuracy"),
        "source_fp32_state_bytes": fp32_state_bytes,
        "int8_state_bytes": int8_state_bytes,
        "state_size_ratio_vs_fp32": size_ratio,
    }
    with run.phase("export"):
        save_checkpoint(int8_checkpoint, int8_model, **metadata)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        json_metrics = {
            key: value
            for key, value in metadata.items()
            if key not in {"source_fp32_checkpoint"}
        }
        metrics_path.write_text(json.dumps(json_metrics, indent=2) + "\n", encoding="utf-8")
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-checkpoint", default=DEFAULT_FP32_CHECKPOINT)
    parser.add_argument("--checkpoint", default=DEFAULT_INT8_CHECKPOINT)
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--log-file", type=Path, help="Replace this efficiency JSONL file for the run.")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Convert/export without downloading SST-2 or computing validation/test metrics.",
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
        log_path=args.log_file,
    )
