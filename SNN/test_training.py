"""Verify training updates, classifier restoration and checkpoint validation offline."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from data.preprocessing import Vocabulary, vocabulary_fingerprint
from SNN import Train
from SNN.checkpoint import load_checkpoint
from SNN.model import ModelConfig, SNNSentimentTransformer


class SNNTrainingTests(unittest.TestCase):
    def test_training_checkpoint_round_trip_and_activity_log(self):
        from datasets import Dataset

        texts = ["very good enjoyable movie", "very bad boring movie"] * 8
        labels = [1, 0] * 8
        vocabulary = Vocabulary(texts)
        config = ModelConfig(vocab_size=len(vocabulary.token_to_id), embed_dim=16, ff_dim=32)
        dataset = {"train": Dataset.from_dict({"sentence": texts, "label": labels})}
        dataset["validation"] = dataset["train"]
        ids = vocabulary.batch_encode(texts[:2])[:, :4]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            vocabulary_path = root / "vocabulary.json"
            vocabulary.save(vocabulary_path)
            torch.manual_seed(42)
            initial = SNNSentimentTransformer(config)
            path = root / "snn.pt"
            log_path = root / "logs.jsonl"
            with (
                patch.object(Train, "prepare_data", return_value=(dataset, vocabulary)),
                patch.object(Train, "vocabulary_fingerprint", return_value=vocabulary_fingerprint(vocabulary_path)),
                redirect_stdout(io.StringIO()),
            ):
                Train.train(
                    config=config, epochs=4, batch_size=8, checkpoint_path=path, log_path=log_path,
                    device="cpu", learning_rate=0.005, sparsity_weight=0.01,
                )
            restored, restored_vocab, metadata = load_checkpoint(path, vocabulary_path)
            self.assertEqual(restored_vocab.token_to_id, vocabulary.token_to_id)
            self.assertEqual(metadata["model_config"], asdict(config))
            self.assertFalse(torch.equal(initial.token_embedding.weight, restored.token_embedding.weight))
            self.assertFalse(any(key.endswith(".mem") for key in restored.state_dict()))
            restored_twice, _, _ = load_checkpoint(path, vocabulary_path)
            torch.testing.assert_close(restored(ids), restored_twice(ids), rtol=0, atol=0)
            epochs = [row for line in log_path.read_text().splitlines() if (row := json.loads(line))["event"] == "epoch"]
            self.assertEqual(len(epochs), 4)
            best = min(epochs, key=lambda row: row["validation"]["loss"])
            self.assertEqual(metadata["epoch"], best["epoch"])
            self.assertLess(epochs[-1]["training"]["loss"], epochs[0]["training"]["loss"])
            self.assertGreater(best["validation"]["total_spikes"], 0)
            self.assertIn("Layer 1 / Q", best["validation"]["firing_rates"])

            Vocabulary(["something else"]).save(vocabulary_path)
            with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
                load_checkpoint(path, vocabulary_path)
