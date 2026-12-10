"""Measure the shipped checkpoints on the same SST-2 validation holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.preprocessing import load_sst2
from SNN.Train import make_loader
from streamlit_app.inference import CHECKPOINT_DIRECTORY, SUPPORTED_MODELS, default_checkpoint_path, load_model
from streamlit_app.metrics import VALIDATION_REPORT
from training_data import SST2Dataset


def evaluate_checkpoints():
    validation = load_sst2(val_fraction=0.1, seed=42)["validation"]
    report = {"validation_examples": len(validation), "checkpoints": {}}
    for name in SUPPORTED_MODELS:
        path = default_checkpoint_path(name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = load_model(name, checkpoint_path=path)
        if name == "SNN":
            batches = make_loader(validation, loaded.vocabulary, 32, loaded.model.config.max_length)
        else:
            batches = DataLoader(SST2Dataset(validation, loaded.vocabulary), batch_size=64)
        correct = 0
        with torch.inference_mode():
            for ids, labels in batches:
                correct += int(loaded.model(ids).argmax(dim=-1).eq(labels).sum())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{path.name} changed during evaluation.")
        report["checkpoints"][path.name] = {"sha256": digest, "validation_correct": correct}
        print(f"{name}: {correct}/{len(validation)} ({correct / len(validation):.2%})", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT_DIRECTORY / VALIDATION_REPORT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = evaluate_checkpoints()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
