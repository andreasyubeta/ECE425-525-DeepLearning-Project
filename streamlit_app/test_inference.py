"""Offline inference checks using the committed checkpoints."""

from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
import unittest

import torch

from quantized_embeddings import PackedBinaryEmbedding, PackedInt8Embedding
from streamlit_app.inference import CHECKPOINT_DIRECTORY, load_model, model_module, run_inference


class CheckpointLoadingTests(unittest.TestCase):
    def test_checkpoints_load_without_module_collisions(self):
        fp32 = load_model("FP32")
        int8 = load_model("INT8")
        bnn = load_model("BNN")
        self.assertIsInstance(fp32.model, model_module("FP32").FP32SentimentTransformer)
        self.assertIs(fp32, load_model("FP32", checkpoint_path=CHECKPOINT_DIRECTORY / "fp32_finetuned.pt"))
        self.assertEqual(fp32.metadata["training_config"]["epochs"], 3)
        self.assertEqual(fp32.metadata["source_fp32_epoch"], 5)
        self.assertIsInstance(int8.model, model_module("INT8").INT8SentimentTransformer)
        self.assertIsInstance(bnn.model, model_module("BNN").BNNSentimentTransformer)
        self.assertFalse(bnn.model.training)
        self.assertEqual(fp32.vocabulary.token_to_id, bnn.vocabulary.token_to_id)
        self.assertFalse(fp32.model.training)
        self.assertFalse(int8.model.training)
        self.assertEqual(fp32.vocabulary.token_to_id, int8.vocabulary.token_to_id)
        self.assertIsInstance(int8.model.token_embedding, PackedInt8Embedding)
        self.assertIsInstance(bnn.model.token_embedding, PackedBinaryEmbedding)
        self.assertEqual(int8.evaluation["token_embedding_bytes"], 408_000)
        self.assertEqual(bnn.evaluation["token_embedding_bytes"], 48_000)
        self.assertIs(load_model("FP32"), fp32)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj", "linear1", "linear2", "classifier"):
            self.assertEqual(getattr(int8.model, name).weight().dtype, torch.qint8)

    def test_mismatched_vocabulary_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            from data.preprocessing import Vocabulary
            Vocabulary(["different words"]).save(path)
            for name in ("FP32", "INT8", "BNN"):
                with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
                    load_model(name, vocabulary_path=path)

    def test_replacing_checkpoint_refreshes_cached_weights(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fp32.pt"
            shutil.copyfile(CHECKPOINT_DIRECTORY / "fp32.pt", path)
            first = load_model("FP32", checkpoint_path=path)
            previous_revision = path.stat().st_mtime_ns
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            checkpoint["model_state_dict"]["classifier.bias"] += 1
            torch.save(checkpoint, path)
            os.utime(path, ns=(previous_revision + 1_000_000_000, previous_revision + 1_000_000_000))
            refreshed = load_model("FP32", checkpoint_path=path)
            self.assertIsNot(first, refreshed)
            torch.testing.assert_close(refreshed.model.classifier.bias, first.model.classifier.bias + 1)

    def test_incompatible_checkpoint_configuration_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fp32.pt"
            checkpoint = torch.load(CHECKPOINT_DIRECTORY / "fp32.pt", map_location="cpu", weights_only=True)
            checkpoint["model_config"]["num_heads"] = 4
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "num_heads must be 2"):
                load_model("FP32", checkpoint_path=path)

    def test_missing_checkpoint_and_unknown_model(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_model("FP32", checkpoint_path=Path(directory) / "missing.pt")
        with self.assertRaisesRegex(ValueError, "not available"):
            load_model("Unknown")

    def test_submitted_inference_matches_direct_model_calls(self):
        for name in ("FP32", "INT8", "BNN"):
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
        for name in ("FP32", "INT8", "BNN"):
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
