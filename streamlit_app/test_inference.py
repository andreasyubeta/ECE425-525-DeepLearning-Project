"""Offline inference checks using the committed checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from streamlit_app.inference import load_model, model_module


class CheckpointLoadingTests(unittest.TestCase):
    def test_both_checkpoints_load_without_module_collisions(self):
        fp32 = load_model("FP32")
        int8 = load_model("INT8")
        self.assertIsInstance(fp32.model, model_module("FP32").FP32SentimentTransformer)
        self.assertIsInstance(int8.model, model_module("INT8").INT8SentimentTransformer)
        self.assertFalse(fp32.model.training)
        self.assertFalse(int8.model.training)
        self.assertEqual(fp32.vocabulary.token_to_id, int8.vocabulary.token_to_id)
        self.assertIs(load_model("FP32"), fp32)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj", "linear1", "linear2", "classifier"):
            self.assertEqual(getattr(int8.model, name).weight().dtype, torch.qint8)

    def test_mismatched_vocabulary_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            from data.preprocessing import Vocabulary
            Vocabulary(["different words"]).save(path)
            with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
                load_model("FP32", vocabulary_path=path)

    def test_missing_checkpoint_and_unimplemented_model(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_model("FP32", checkpoint_path=Path(directory) / "missing.pt")
        with self.assertRaisesRegex(ValueError, "not available"):
            load_model("SNN")


if __name__ == "__main__":
    unittest.main()
