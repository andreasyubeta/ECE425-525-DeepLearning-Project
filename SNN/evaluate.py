"""Evaluate a trained SNN or sweep neuron settings on the same SST-2 rows."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
import time

import torch
from torch import nn

from data.preprocessing import PAD_ID, load_sst2
from SNN.checkpoint import DEFAULT_CHECKPOINT, load_checkpoint
from SNN.Train import make_loader, run_epoch, select_device
from training_metrics import model_statistics


def single_text_latency(model, examples, device):
    """Measure warm batch-one forward latency with tokenization and telemetry excluded."""
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    model.eval()
    samples = []
    with torch.inference_mode():
        for sample in examples[:3]:
            model(sample)
        synchronize()
        for sample in examples:
            start = time.perf_counter()
            model(sample)
            synchronize()
            samples.append((time.perf_counter() - start) * 1_000)
    return median(samples)


def evaluate_fp32(model, loader, device):
    """Evaluate the reference and count zero ReLU activations on valid tokens."""
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss = correct = seen = relu_zeros = relu_opportunities = 0
    model.eval()
    with torch.inference_mode():
        for ids, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            outputs = model.forward_with_intermediates(ids)
            logits = outputs["logits"]
            hidden = outputs["ffn_hidden"]
            valid = ids.ne(PAD_ID).unsqueeze(-1)
            relu_zeros += int((hidden.eq(0) & valid).sum())
            relu_opportunities += int(valid.sum()) * hidden.shape[-1]
            loss += float(criterion(logits, labels))
            correct += int(logits.argmax(-1).eq(labels).sum())
            seen += labels.numel()
    return {
        "loss": loss / seen,
        "accuracy": correct / seen,
        "examples": seen,
        "ffn_relu_zero_fraction": relu_zeros / relu_opportunities,
    }


def evaluate_checkpoint(
    checkpoint, *, split="validation", limit=None, batch_size=32, device="auto",
    timesteps=None, thresholds=None, betas=None, compare_fp32=False,
):
    model, vocabulary, metadata = load_checkpoint(checkpoint)
    device = select_device(device)
    model.to(device)
    training = model.config.neurons
    loader = make_loader(
        load_sst2()[split], vocabulary, batch_size, model.config.max_length, limit=limit,
    )
    examples = [
        row[row.ne(PAD_ID)].unsqueeze(0).to(device) for row in loader.dataset.input_ids[:20]
    ]
    # Change one parameter at a time and include the trained configuration once.
    variants = [training]
    for key, values in (("timesteps", timesteps), ("threshold", thresholds), ("beta", betas)):
        variants.extend(replace(training, **{key: value}) for value in (values or ()))
    results = []
    for settings in dict.fromkeys(variants):
        model.configure_neurons(settings)
        results.append({
            "model": "SNN",
            "settings": asdict(settings),
            "uses_trained_neuron_settings": settings == training,
            **run_epoch(model, loader, device),
            **model_statistics(model),
            "median_forward_ms": single_text_latency(model, examples, device),
        })
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": metadata["epoch"],
        "checkpoint_training_loss": metadata["training_loss"],
        "checkpoint_validation_loss": metadata["validation_loss"],
        "split": split,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "latency_examples": len(examples),
        "results": results,
    }

    if compare_fp32:
        from copy import deepcopy

        from streamlit_app.inference import load_model

        reference = load_model("FP32")
        if reference.vocabulary.token_to_id != vocabulary.token_to_id:
            raise ValueError("FP32 and SNN must use the same vocabulary for comparison.")
        fp32 = deepcopy(reference.model).to(device)
        results.append({
            "model": "FP32",
            **evaluate_fp32(fp32, loader, device),
            **model_statistics(fp32),
            "median_forward_ms": single_text_latency(fp32, examples, device),
            "checkpoint_training_loss": reference.metadata.get("training_loss"),
            "checkpoint_validation_loss": reference.metadata.get("validation_loss"),
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--timesteps", type=int, nargs="+")
    parser.add_argument("--thresholds", type=float, nargs="+")
    parser.add_argument("--betas", type=float, nargs="+")
    parser.add_argument("--compare-fp32", action="store_true")
    args = vars(parser.parse_args())
    threads = args.pop("threads")
    if threads is not None:
        torch.set_num_threads(threads)
    print(json.dumps(evaluate_checkpoint(**args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
