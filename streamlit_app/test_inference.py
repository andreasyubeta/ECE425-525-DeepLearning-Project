"""Offline inference checks using the committed checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from streamlit_app.inference import load_model, model_module, run_inference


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

    def test_submitted_inference_matches_direct_model_calls(self):
        for name in ("FP32", "INT8"):
            for text in ("This movie was wonderful!", "terrible film", "unseenword123", "good " * 40):
                with self.subTest(model=name, text=text):
                    loaded = load_model(name)
                    with torch.inference_mode():
                        expected = loaded.model(loaded.vocabulary.batch_encode([text]))[0]
                    result = run_inference(name, text)
                    torch.testing.assert_close(result["logits"], expected)
                    torch.testing.assert_close(result["probabilities"], expected.softmax(dim=-1))
                    self.assertEqual(result["prediction"], int(expected.argmax()))
                    self.assertEqual(result["class_labels"], ("negative", "positive"))

    def test_heatmaps_exclude_padding_and_preserve_repeated_positions(self):
        for name in ("FP32", "INT8"):
            result = run_inference(name, "Good good movie!")
            self.assertEqual(result["token_labels"], ["1: good", "2: good", "3: movie", "4: !"])
            self.assertEqual(result["attention_weights"].shape, (2, 4, 4))
            for key in ("q", "k", "v"):
                self.assertEqual(result[key].shape, (2, 4, 32))
            self.assertEqual(result["ffn_hidden"].shape, (4, 128))
            torch.testing.assert_close(result["attention_weights"].sum(-1), torch.ones(2, 4))
            long = run_inference(name, "good " * 40)
            self.assertTrue(long["truncated"])
            self.assertEqual(len(long["token_labels"]), 32)
            empty = run_inference(name, "")
            self.assertEqual(empty["token_labels"], ["1: <unk>"])


if __name__ == "__main__":
    unittest.main()
