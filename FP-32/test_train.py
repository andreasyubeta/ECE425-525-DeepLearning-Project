# Purpose:
# Verify that FP32 training updates weights, selects the best validation epoch,
# and writes a checkpoint that can be restored for inference without SST-2 access.

import contextlib
import io
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from data.preprocessing import Vocabulary, vocabulary_fingerprint
from model import FP32SentimentTransformer

# The tracked name is Train.py; loading by path also works on macOS checkouts
# whose existing directory entry retained the lowercase spelling.
train_spec = importlib.util.spec_from_file_location("fp32_training", Path(__file__).with_name("Train.py"))
train = importlib.util.module_from_spec(train_spec)
train_spec.loader.exec_module(train)


class TrainingTests(unittest.TestCase):
    def test_training_saves_best_epoch_and_restores_identical_predictions(self):
        vocabulary = Vocabulary(["good movie", "bad movie"])
        # No test split is supplied: training and checkpoint selection must not
        # require access to the held-out test set.
        dataset = {
            "train": {"sentence": ["good movie", "bad movie"] * 2, "label": [1, 0] * 2},
            "validation": {"sentence": ["good movie", "bad movie"], "label": [1, 0]},
        }
        best_state = {}
        validation_calls = 0

        def validation(model, *args):
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls == 1:
                best_state.update({key: value.detach().clone() for key, value in model.state_dict().items()})
                return 0.4, 0.75
            return 0.6, 0.5

        with TemporaryDirectory() as directory:
            vocabulary_path = Path(directory) / "vocabulary.json"
            vocabulary.save(vocabulary_path)
            checkpoint_path = Path(directory) / "checkpoints" / "fp32.pt"
            log_path = Path(directory) / "fp32_efficiency.jsonl"
            log_path.write_text('{"event": "old_run"}\n')
            with (
                patch.object(train, "prepare_data", return_value=(dataset, vocabulary)),
                patch.object(train, "DEFAULT_VOCABULARY_PATH", vocabulary_path),
                patch.object(train, "PROJECT_ROOT", Path(directory)),
                patch.object(train, "evaluate", side_effect=validation),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = train.train(epochs=2, batch_size=2, checkpoint_path=checkpoint_path,
                                     device="cpu", log_path=log_path)
            self.assertEqual(result, checkpoint_path.resolve())
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["validation_loss"], 0.4)
            self.assertEqual(
                checkpoint["vocabulary_sha256"],
                vocabulary_fingerprint(vocabulary_path),
            )
            self.assertEqual(list(checkpoint_path.parent.iterdir()), [checkpoint_path])
            events = [json.loads(line) for line in log_path.read_text().splitlines()]
            self.assertNotIn("old_run", [row["event"] for row in events])
            epochs = [row for row in events if row["event"] == "epoch"]
            self.assertEqual(len(epochs), 2)
            self.assertEqual(events[-1]["status"], "completed")
            self.assertEqual(events[-1]["completed_epochs"], 2)
            self.assertEqual(events[-1]["best_epoch"], 1)
            self.assertEqual(events[-1]["checkpoint_bytes"], checkpoint_path.stat().st_size)
            self.assertEqual(events[-1]["training_examples"], 8)
            self.assertGreater(epochs[0]["training_examples_per_second"], 0)
            self.assertTrue(0 <= epochs[0]["training_accuracy"] <= 1)

        torch.manual_seed(42)
        initial = FP32SentimentTransformer()
        restored = FP32SentimentTransformer()
        restored.load_state_dict(checkpoint["model_state_dict"])
        self.assertFalse(torch.equal(initial.classifier.weight, restored.classifier.weight))
        for name, value in restored.state_dict().items():
            torch.testing.assert_close(value, best_state[name])
            self.assertEqual(checkpoint["model_state_dict"][name].device.type, "cpu")

        expected = FP32SentimentTransformer()
        expected.load_state_dict(best_state)
        restored.eval()
        expected.eval()
        with torch.no_grad():
            ids = vocabulary.batch_encode(["good movie"])
            torch.testing.assert_close(restored(ids), expected(ids))

    def test_failed_save_preserves_previous_checkpoint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fp32.pt"
            path.write_bytes(b"previous checkpoint")
            with patch.object(train.torch, "save", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    train.save_checkpoint(path, FP32SentimentTransformer())
            self.assertEqual(path.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_invalid_settings_rejected_before_loading_data(self):
        with patch.object(train, "prepare_data") as prepare:
            for settings in ({"epochs": 0}, {"batch_size": 0}, {"learning_rate": float("nan")}):
                with self.subTest(settings=settings):
                    with self.assertRaises(ValueError):
                        train.train(**settings)
            prepare.assert_not_called()

    def test_data_failure_replaces_log_and_records_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "efficiency.jsonl"
            path.write_text("previous run")
            with patch.object(train, "prepare_data", side_effect=RuntimeError("data unavailable")):
                with self.assertRaisesRegex(RuntimeError, "data unavailable"):
                    train.train(log_path=path, device="cpu")
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(events[-1]["status"], "failed")
            self.assertEqual(events[-1]["error"], "data unavailable")


if __name__ == "__main__":
    unittest.main()
