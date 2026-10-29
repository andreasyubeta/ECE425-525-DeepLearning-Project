"""Checkpoint/export checks for INT8 conversion."""

import contextlib
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from data.preprocessing import Vocabulary
from model import build_int8_from_fp32_checkpoint, load_int8_checkpoint
import Train as train


class INT8ConversionTests(unittest.TestCase):
    def _make_fp32_checkpoint(self, path, vocabulary_path):
        # Reuse the real trained FP32 checkpoint format but with the repository's
        # existing source checkpoint to avoid duplicating architecture code here.
        source = torch.load(train.DEFAULT_FP32_CHECKPOINT, map_location="cpu", weights_only=True)
        source = dict(source)
        source["vocabulary_sha256"] = hashlib.sha256(vocabulary_path.read_bytes()).hexdigest()
        torch.save(source, path)

    def test_exported_checkpoint_restores_identical_int8_predictions(self):
        vocabulary = Vocabulary(["good movie", "bad movie"])
        dataset = {
            "validation": {"sentence": ["good movie", "bad movie"], "label": [1, 0]},
            "test": {"sentence": ["good movie", "bad movie"], "label": [1, 0]},
        }
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            vocabulary_path = directory / "vocabulary.json"
            vocabulary.save(vocabulary_path)
            fp32_path = directory / "fp32.pt"
            int8_path = directory / "int8.pt"
            metrics_path = directory / "int8_metrics.json"
            self._make_fp32_checkpoint(fp32_path, vocabulary_path)

            with (
                patch.object(train, "prepare_data", return_value=(dataset, vocabulary)),
                patch.object(train, "DEFAULT_VOCABULARY_PATH", vocabulary_path),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = train.convert(
                    fp32_checkpoint=fp32_path,
                    int8_checkpoint=int8_path,
                    metrics_path=metrics_path,
                    batch_size=2,
                )
            self.assertEqual(result, int8_path.resolve())
            self.assertTrue(metrics_path.exists())

            original, _ = build_int8_from_fp32_checkpoint(fp32_path)
            restored, checkpoint = load_int8_checkpoint(int8_path)
            ids = vocabulary.batch_encode(["good movie"])
            with torch.no_grad():
                torch.testing.assert_close(original(ids), restored(ids))
            self.assertEqual(checkpoint["quantization_config"]["weight_dtype"], "qint8")
            self.assertIsNotNone(checkpoint["validation_accuracy"])
            self.assertGreater(checkpoint["source_fp32_state_bytes"], checkpoint["int8_state_bytes"])

    def test_skip_evaluation_does_not_load_dataset(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            vocabulary_path = directory / "vocabulary.json"
            Vocabulary(["good movie"]).save(vocabulary_path)
            fp32_path = directory / "fp32.pt"
            self._make_fp32_checkpoint(fp32_path, vocabulary_path)
            with (
                patch.object(train, "DEFAULT_VOCABULARY_PATH", vocabulary_path),
                patch.object(train, "prepare_data") as prepare,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train.convert(
                    fp32_checkpoint=fp32_path,
                    int8_checkpoint=directory / "int8.pt",
                    metrics_path=directory / "metrics.json",
                    evaluate_data=False,
                )
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
