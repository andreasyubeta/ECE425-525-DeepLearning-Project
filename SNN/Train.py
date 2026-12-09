"""Train a spiking sentiment Transformer with the shared SST-2 splits."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate

from data.preprocessing import DEFAULT_VOCABULARY_PATH, PAD_ID, prepare_data, vocabulary_fingerprint
from SNN.checkpoint import CHECKPOINT_FORMAT, CLASS_LABELS, DEFAULT_CHECKPOINT
from SNN.model import ModelConfig, NeuronSettings, SNNSentimentTransformer, SpikeActivity
from training_data import SST2Dataset, save_checkpoint
from training_metrics import EfficiencyLog, model_statistics


def select_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or --device auto.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device cpu or --device auto.")
    return torch.device(name)


def trim_padding(rows):
    ids, labels = default_collate(rows)
    width = int(ids.ne(PAD_ID).sum(dim=1).max())
    return ids[:, :width].contiguous(), labels


def make_loader(split, vocabulary, batch_size, max_length, *, limit=None, shuffle_seed=None):
    if limit is not None:
        if not 1 <= limit <= len(split):
            raise ValueError(f"Subset size must be between 1 and {len(split)}.")
        split = split.select(range(limit))
    encoded = SST2Dataset(split, vocabulary)
    encoded.input_ids = encoded.input_ids[:, :max_length]
    return DataLoader(
        encoded, batch_size=batch_size, collate_fn=trim_padding, shuffle=shuffle_seed is not None,
        generator=torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None,
    )


def run_epoch(model, loader, device, *, optimizer=None, clip_norm=1.0, sparsity_weight=0.0):
    """Measure classification and event totals without storing spike histories."""
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    classification_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    all_counts = all_opportunities = None
    seen = 0
    with torch.set_grad_enabled(training):
        for input_ids, labels in loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            activity = SpikeActivity(input_ids.ne(PAD_ID), differentiable=training and sparsity_weight > 0)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, activity=activity)
            classification = loss_function(logits, labels)
            counts, opportunities = activity.totals()
            if training:
                loss = classification
                if sparsity_weight:
                    # Omit the final representation alias from the objective.
                    loss = loss + sparsity_weight * counts[:-1].sum() / opportunities[:-1].sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
                optimizer.step()

            batch_size = labels.numel()
            seen += batch_size
            classification_sum += classification.detach() * batch_size
            correct += logits.detach().argmax(-1).eq(labels).sum()
            batch_counts = counts.detach().to(torch.int64)
            if all_counts is None:
                all_counts, all_opportunities = batch_counts, opportunities
            else:
                all_counts += batch_counts
                all_opportunities += opportunities

    if not seen:
        raise ValueError("Training and evaluation require nonempty splits.")
    loss = float(classification_sum) / seen
    if not math.isfinite(loss):
        raise RuntimeError("Classification loss is nonfinite.")
    # Accumulate the denominators on device, transfer only one vector per epoch.
    rates = (all_counts / all_opportunities).tolist()
    total_spikes = int(all_counts[:-1].sum())
    opportunities = int(all_opportunities[:-1].sum())
    return {
        "loss": loss,
        "accuracy": float(correct) / seen,
        "examples": seen,
        "firing_rates": dict(zip(activity.counts, rates)),
        "total_spikes": total_spikes,
        "firing_rate": total_spikes / opportunities,
        "spike_sparsity": 1 - total_spikes / opportunities,
    }


def train(
    *, config=ModelConfig(), epochs=6, batch_size=32, learning_rate=0.001, seed=42,
    device="auto", clip_norm=1.0, patience=3, sparsity_weight=0.0, train_limit=None,
    validation_limit=None, checkpoint_path=DEFAULT_CHECKPOINT, log_path=None,
):
    checkpoint_path = Path(checkpoint_path).resolve()
    if checkpoint_path == DEFAULT_VOCABULARY_PATH.resolve():
        raise ValueError("Choose a checkpoint path other than the shared vocabulary.")
    if epochs < 1 or batch_size < 1 or patience < 0:
        raise ValueError("Epochs and batch size must be positive and patience nonnegative.")
    for value in (learning_rate, clip_norm):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Learning rate and gradient clip must be finite and positive.")
    if not math.isfinite(sparsity_weight) or sparsity_weight < 0:
        raise ValueError("Sparsity weight must be finite and nonnegative.")
    device = select_device(device)
    torch.manual_seed(seed)
    training_config = {
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "seed": seed, "split_seed": 42, "val_fraction": 0.1, "clip_norm": clip_norm,
        "patience": patience, "sparsity_weight": sparsity_weight,
        "train_limit": train_limit, "validation_limit": validation_limit,
    }
    model_config = asdict(config)
    with EfficiencyLog(
        "SNN", "training", device=device, log_path=log_path,
        settings={**training_config, "model_config": model_config},
        protected_paths=(checkpoint_path, DEFAULT_VOCABULARY_PATH),
    ) as run:
        with run.phase("data_preparation"):
            dataset, vocabulary = prepare_data()
            if config.vocab_size != len(vocabulary.token_to_id):
                raise ValueError("Model vocabulary size must match the shared SST-2 mapping.")
            fingerprint = vocabulary_fingerprint()
            training = make_loader(
                dataset["train"], vocabulary, batch_size, config.max_length,
                limit=train_limit, shuffle_seed=seed,
            )
            validation = make_loader(
                dataset["validation"], vocabulary, batch_size, config.max_length,
                limit=validation_limit,
            )
        with run.phase("model_setup"):
            model = SNNSentimentTransformer(config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        run.record("model", **model_statistics(model))
        best_loss = float("inf")
        best_epoch = 0
        print(f"Device {device} | {len(training.dataset)} train | {len(validation.dataset)} validation", flush=True)
        for epoch in range(1, epochs + 1):
            with run.phase("training", epoch=epoch, examples=len(training.dataset), batches=len(training)) as phase:
                train_metrics = run_epoch(
                    model, training, device, optimizer=optimizer, clip_norm=clip_norm,
                    sparsity_weight=sparsity_weight,
                )
                phase.update(train_metrics)
            with run.phase("validation", epoch=epoch, examples=len(validation.dataset), batches=len(validation)) as phase:
                validation_metrics = run_epoch(model, validation, device)
                phase.update(validation_metrics)
            print(
                f"Epoch {epoch}/{epochs} | train loss {train_metrics['loss']:.4f} | "
                f"val loss {validation_metrics['loss']:.4f} | val accuracy {validation_metrics['accuracy']:.2%} | "
                f"val firing {validation_metrics['firing_rate']:.2%}", flush=True,
            )
            run.record("epoch", epoch=epoch, training=train_metrics, validation=validation_metrics)
            if validation_metrics["loss"] < best_loss:
                best_loss, best_epoch = validation_metrics["loss"], epoch
                save_checkpoint(
                    checkpoint_path, model, format=CHECKPOINT_FORMAT, epoch=epoch,
                    model_config=model_config, training_config=training_config,
                    class_labels=list(CLASS_LABELS), vocabulary_sha256=fingerprint,
                    training_loss=train_metrics["loss"], training_accuracy=train_metrics["accuracy"],
                    validation_loss=best_loss, validation_accuracy=validation_metrics["accuracy"],
                    validation_activity=validation_metrics["firing_rates"],
                )
                run.record("checkpoint_saved", epoch=epoch, path=str(checkpoint_path))
            run.summary.update(completed_epochs=epoch, best_epoch=best_epoch, best_validation_loss=best_loss)
            if patience and epoch - best_epoch >= patience:
                print(f"Early stopping after {patience} epochs without improvement.", flush=True)
                break
    print(f"Saved best epoch {best_epoch} to {checkpoint_path}", flush=True)
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=int, help="Set the number of PyTorch CPU threads.")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=3, help="Use 0 to disable early stopping.")
    parser.add_argument("--sparsity-weight", type=float, default=0.0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoint", dest="checkpoint_path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--log-file", dest="log_path", type=Path)
    parser.add_argument("--max-length", type=int, default=ModelConfig.max_length)
    parser.add_argument("--embed-dim", type=int, default=ModelConfig.embed_dim)
    parser.add_argument("--num-heads", type=int, default=ModelConfig.num_heads)
    parser.add_argument("--num-layers", type=int, default=ModelConfig.num_layers)
    parser.add_argument("--ff-dim", type=int, default=ModelConfig.ff_dim)
    parser.add_argument("--timesteps", type=int, default=NeuronSettings.timesteps)
    parser.add_argument("--threshold", type=float, default=NeuronSettings.threshold)
    parser.add_argument("--beta", type=float, default=NeuronSettings.beta)
    parser.add_argument("--surrogate-slope", type=float, default=ModelConfig.surrogate_slope)
    args = vars(parser.parse_args())
    threads = args.pop("threads")
    if threads is not None:
        torch.set_num_threads(threads)
    settings = NeuronSettings(**{key: args.pop(key) for key in ("timesteps", "threshold", "beta")})
    config_keys = "max_length", "embed_dim", "num_heads", "num_layers", "ff_dim", "surrogate_slope"
    config = ModelConfig(neurons=settings, **{key: args.pop(key) for key in config_keys})
    train(config=config, **args)


if __name__ == "__main__":
    main()
