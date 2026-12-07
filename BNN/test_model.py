"""Offline BNN architecture tests that do not download SST-2."""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from BNN.model import BinaryLinear, BNNSentimentTransformer, build_bnn_from_fp32_checkpoint

FP32_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"


class BinaryLayerTests(unittest.TestCase):
    def test_binary_linear_uses_only_plus_or_minus_one_and_backpropagates(self):
        layer = BinaryLinear(3, 2)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.2, -0.3, 0.0], [-0.1, 0.4, -0.8]]))
            layer.bias.zero_()
        binary = layer.binarized_weight()
        self.assertEqual(set(binary.detach().flatten().tolist()), {-1.0, 1.0})
        output = layer(torch.ones(1, 3)).sum()
        output.backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertGreater(layer.weight.grad.abs().sum().item(), 0.0)


class BNNModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.source = build_bnn_from_fp32_checkpoint(FP32_CHECKPOINT)
        cls.model.eval()

    def test_only_qkv_projection_modules_are_binary(self):
        for name in ("q_proj", "k_proj", "v_proj"):
            self.assertIsInstance(getattr(self.model, name), BinaryLinear)
        for name in ("out_proj", "linear1", "linear2", "classifier"):
            self.assertIsInstance(getattr(self.model, name), nn.Linear)

    def test_streamlit_outputs_have_expected_shapes(self):
        ids = torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long)
        with torch.inference_mode():
            outputs = self.model.forward_with_intermediates(ids).as_dict()
        self.assertEqual(outputs["logits"].shape, (1, 2))
        self.assertEqual(outputs["attention_weights"].shape, (1, 2, 5, 5))
        self.assertEqual(outputs["q"].shape, (1, 2, 5, 32))
        self.assertEqual(outputs["k"].shape, (1, 2, 5, 32))
        self.assertEqual(outputs["v"].shape, (1, 2, 5, 32))
        self.assertEqual(outputs["ffn_hidden"].shape, (1, 5, 128))
        for key in ("binary_q_weights", "binary_k_weights", "binary_v_weights"):
            self.assertEqual(outputs[key].shape, (64, 64))
            self.assertTrue(torch.all((outputs[key] == 1) | (outputs[key] == -1)))

    def test_right_padding_does_not_change_prediction(self):
        short = torch.tensor([[2, 3, 4]], dtype=torch.long)
        padded = torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long)
        with torch.inference_mode():
            a = self.model(short)
            b = self.model(padded)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
