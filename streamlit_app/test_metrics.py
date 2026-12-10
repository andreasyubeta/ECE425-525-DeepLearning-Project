"""Verify checkpoint-specific validation and the bit-operation accounting."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from BNN.model import BINARY_LAYER_NAMES, QKV_LAYER_NAMES, BNNSentimentTransformer

from streamlit_app.metrics import (
    VALIDATION_REPORT, checkpoint_validation, deployment_parameter_bytes, forward_bit_operations,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_validation_measurement_follows_the_checkpoint_contents(self):
        saved = {"validation_accuracy": 0.75, "training_config": {"validation_limit": 8}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snn.pt"
            path.write_bytes(b"first checkpoint")
            report = {
                "validation_examples": 10,
                "checkpoints": {
                    path.name: {
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "validation_correct": 9,
                    },
                },
            }
            path.with_name(VALIDATION_REPORT).write_text(json.dumps(report), encoding="utf-8")
            measured = checkpoint_validation(path, saved)
            self.assertEqual(measured["validation_accuracy"], 0.9)
            self.assertEqual(measured["validation_examples"], 10)
            path.write_bytes(b"replacement checkpoint")
            fallback = checkpoint_validation(path, saved)
            self.assertEqual(fallback["validation_accuracy"], 0.75)
            self.assertEqual(fallback["validation_examples"], 8)
            self.assertEqual(fallback["validation_source"], "Checkpoint")

    def test_bnn_estimate_packs_projection_weights_and_keeps_float_bias(self):
        model = BNNSentimentTransformer()
        self.assertEqual(deployment_parameter_bytes("FP32", model, {}), 1_678_600)
        self.assertEqual(deployment_parameter_bytes("BNN", model, {}), 1_551_128)
        legacy = BNNSentimentTransformer(binary_layers=QKV_LAYER_NAMES)
        self.assertEqual(deployment_parameter_bytes("BNN", legacy, {}), 1_630_984)

    def test_forward_bit_operations_include_attention_and_linear_precision(self):
        config = {"embed_dim": 2, "num_heads": 1, "ff_dim": 3, "num_layers": 1, "num_classes": 2}
        self.assertEqual(forward_bit_operations("FP32", config, 3), 130_944)
        self.assertEqual(forward_bit_operations("INT8", config, 3), 46_464)
        self.assertEqual(forward_bit_operations("BNN", config, 3, binary_layers=QKV_LAYER_NAMES), 95_232)
        self.assertEqual(forward_bit_operations("BNN", config, 3, binary_layers=BINARY_LAYER_NAMES), 43_648)
        self.assertEqual(forward_bit_operations("SNN", config, 3, timesteps=1), 13_968)
        self.assertEqual(forward_bit_operations("SNN", config, 3, timesteps=4), 30_528)
        self.assertLess(forward_bit_operations("INT8", config, 2), forward_bit_operations("INT8", config, 3))
