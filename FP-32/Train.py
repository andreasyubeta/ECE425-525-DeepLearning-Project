# Purpose:
# Train the FP32 transformer on the shared SST-2 splits and vocabulary.
# Save the epoch with the lowest validation loss for later Streamlit inference.

import argparse
import hashlib
from io import BytesIO
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import (
    DEFAULT_VOCABULARY_PATH, MAX_LENGTH, PAD_ID, VOCAB_SIZE, load_checkpoint_vocabulary,
    prepare_data, vocabulary_fingerprint,
)
from model import EMBED_DIM, FF_DIM, NUM_HEADS, FP32SentimentTransformer
from training_data import SST2Dataset, save_checkpoint
from training_metrics import EfficiencyLog, model_statistics


DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"
DEFAULT_FINE_TUNED_PATH = DEFAULT_CHECKPOINT_PATH.with_name("fp32_finetuned.pt")
DEFAULT_FINE_TUNING_LOG = PROJECT_ROOT / "logs" / "fp32_finetuning_efficiency.jsonl"
BATCH_SIZE = 64
NUM_EPOCHS = 5
LEARNING_RATE = 3e-4


def evaluate(model, data_loader, loss_function, device):
    """Return example-weighted loss and accuracy without updating parameters."""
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


def train(
    *,
    epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    checkpoint_path=None,
    init_checkpoint=None,
    seed=42,
    device="auto",
    log_path=None,
):
    """Run full training/validation and return the best checkpoint's path."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if init_checkpoint is not None:
        init_checkpoint = Path(init_checkpoint).resolve()
        checkpoint_path = Path(checkpoint_path or DEFAULT_FINE_TUNED_PATH).resolve()
        if checkpoint_path in {init_checkpoint, DEFAULT_CHECKPOINT_PATH.resolve()}:
            raise ValueError("Fine-tuning requires a checkpoint path separate from its source and the FP32 baseline.")
        log_path = log_path or DEFAULT_FINE_TUNING_LOG
    else:
        checkpoint_path = Path(checkpoint_path or DEFAULT_CHECKPOINT_PATH).resolve()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    with EfficiencyLog(
        "FP32", "fine_tuning" if init_checkpoint else "training", device=device, log_path=log_path,
        settings={
            "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate, "seed": seed,
            "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        },
        protected_paths=tuple(
            path for path in (checkpoint_path, init_checkpoint, DEFAULT_CHECKPOINT_PATH, DEFAULT_VOCABULARY_PATH)
            if path is not None
        ),
    ) as run:
        return _train(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
            checkpoint_path=checkpoint_path, init_checkpoint=init_checkpoint, seed=seed, device=device, run=run,
        )


def _train(*, epochs, batch_size, learning_rate, checkpoint_path, init_checkpoint, seed, device, run):
    torch.manual_seed(seed)

    # Keep the shared split seed at its default (42); --seed controls model
    # initialization and batch ordering without changing the saved vocabulary.
    with run.phase("data_preparation"):
        dataset, vocabulary = prepare_data()
        vocabulary_sha256 = vocabulary_fingerprint(DEFAULT_VOCABULARY_PATH)
        train_loader = DataLoader(
            SST2Dataset(dataset["train"], vocabulary),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        validation_loader = DataLoader(
            SST2Dataset(dataset["validation"], vocabulary), batch_size=batch_size
        )
        training_tokens = int(train_loader.dataset.input_ids.ne(PAD_ID).sum())
    with run.phase("model_setup"):
        dropout = 0.1
        source_metadata = {}
        if init_checkpoint is not None:
            payload = init_checkpoint.read_bytes()
            source = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            load_checkpoint_vocabulary(source, DEFAULT_VOCABULARY_PATH)
            dropout = float(source.get("model_config", {}).get("dropout", dropout))
            source_metadata = {
                "source_fp32_checkpoint": (
                    init_checkpoint.relative_to(PROJECT_ROOT).as_posix()
                    if init_checkpoint.is_relative_to(PROJECT_ROOT) else str(init_checkpoint)
                ),
                "source_fp32_sha256": hashlib.sha256(payload).hexdigest(),
                "source_fp32_epoch": source.get("epoch"),
            }
        model = FP32SentimentTransformer(dropout=dropout)
        if init_checkpoint is not None:
            model.load_state_dict(source["model_state_dict"])
        model.to(device)
        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    run.record("model", **model_statistics(model), training_examples=len(train_loader.dataset),
               validation_examples=len(validation_loader.dataset))
    best_validation_loss = float("inf")
    best_epoch = 0
    training_seconds = 0.0
    validation_seconds = 0.0
    processed_examples = 0

    print(f"Training examples: {len(train_loader.dataset)}", flush=True)
    print(f"Validation examples: {len(validation_loader.dataset)}", flush=True)
    print(f"Shared vocabulary: {DEFAULT_VOCABULARY_PATH}", flush=True)
    print(f"Device: {device} | Checkpoint: {checkpoint_path}", flush=True)

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        with run.phase("training", epoch=epoch, examples=len(train_loader.dataset),
                       batches=len(train_loader), tokens=training_tokens) as training:
            model.train()  # Re-enable dropout after the previous validation pass.
            total_loss = 0.0
            total_examples = 0
            total_correct = 0
            for input_ids, labels in train_loader:
                input_ids, labels = input_ids.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids)
                loss = loss_function(logits, labels)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Training loss is nonfinite; check data and training settings.")
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * labels.size(0)
                total_examples += labels.size(0)
                total_correct += (logits.argmax(dim=1) == labels).sum().item()
            training_loss = total_loss / total_examples
            training.update(loss=training_loss, accuracy=total_correct / total_examples)
        training_seconds += training["wall_seconds"]
        processed_examples += total_examples
        with run.phase("validation", epoch=epoch, examples=len(validation_loader.dataset),
                       batches=len(validation_loader)) as validation:
            validation_loss, accuracy = evaluate(model, validation_loader, loss_function, device)
            if not math.isfinite(validation_loss) or not math.isfinite(accuracy):
                raise RuntimeError("Validation metrics are nonfinite; the checkpoint was not updated.")
            validation.update(loss=validation_loss, accuracy=accuracy)
        validation_seconds += validation["wall_seconds"]
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {training_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | Val Accuracy: {accuracy:.2%}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            save_start = time.perf_counter()
            save_checkpoint(
                checkpoint_path,
                model,
                epoch=epoch,
                training_loss=training_loss,
                validation_loss=validation_loss,
                validation_accuracy=accuracy,
                validation_examples=len(validation_loader.dataset),
                **source_metadata,
                model_config={
                    "vocab_size": VOCAB_SIZE,
                    "max_length": MAX_LENGTH,
                    "embed_dim": EMBED_DIM,
                    "num_heads": NUM_HEADS,
                    "ff_dim": FF_DIM,
                    "num_layers": 1,
                    "num_classes": 2,
                    "dropout": dropout,
                },
                training_config={
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "seed": seed,
                    "split_seed": 42,
                    "val_fraction": 0.1,
                },
                vocabulary_path=DEFAULT_VOCABULARY_PATH.relative_to(PROJECT_ROOT).as_posix(),
                vocabulary_sha256=vocabulary_sha256,
                class_labels=["negative", "positive"],
            )
            best_validation_loss = validation_loss
            best_epoch = epoch
            print(f"Saved best checkpoint (epoch {epoch}).", flush=True)
            run.record("checkpoint_saved", epoch=epoch, path=str(checkpoint_path),
                       checkpoint_bytes=checkpoint_path.stat().st_size,
                       wall_seconds=time.perf_counter() - save_start)
            run.summary["best_validation_accuracy"] = accuracy

        run.record(
            "epoch", epoch=epoch, wall_seconds=time.perf_counter() - epoch_start,
            training_loss=training_loss, training_accuracy=training["accuracy"],
            validation_loss=validation_loss, validation_accuracy=accuracy,
            training_seconds=training["wall_seconds"], validation_seconds=validation["wall_seconds"],
            training_examples_per_second=training["examples_per_second"],
        )
        run.summary.update(
            completed_epochs=epoch, best_epoch=best_epoch, best_validation_loss=best_validation_loss,
            training_seconds=training_seconds, validation_seconds=validation_seconds,
            training_examples=processed_examples,
            training_examples_per_second=processed_examples / training_seconds,
            checkpoint_path=str(checkpoint_path), checkpoint_bytes=checkpoint_path.stat().st_size,
        )

    print(f"Best epoch: {best_epoch} | Validation loss: {best_validation_loss:.4f}", flush=True)
    print(f"Weights saved to: {checkpoint_path}", flush=True)
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description="Train FP32 and save its best validation checkpoint.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Output checkpoint path.")
    parser.add_argument("--init-checkpoint", type=Path, help="Start from a saved FP32 checkpoint.")
    parser.add_argument("--log-file", type=Path, help="Replace this efficiency JSONL file for the run.")
    args = parser.parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        checkpoint_path=args.checkpoint,
        init_checkpoint=args.init_checkpoint,
        seed=args.seed,
        device=args.device,
        log_path=args.log_file,
    )


if __name__ == "__main__":
    main()
