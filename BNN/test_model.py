"""Offline BNN architecture tests that do not download SST-2."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from BNN.model import (
    BINARY_LAYER_NAMES, QKV_LAYER_NAMES, BinaryLinear, BinaryTrainingEmbedding, BNNSentimentTransformer,
    build_bnn_from_fp32_checkpoint, load_bnn_checkpoint,
)
from quantized_embeddings import PackedBinaryEmbedding, token_embedding_storage_bytes

FP32_CHECKPOINT = PROJECT_ROOT / "streamlit_app" / "checkpoints" / "fp32.pt"


class BinaryLayerTests(unittest.TestCase):
    def test_binary_lookup_packs_signs_preserves_padding_and_backpropagates(self):
        row = torch.tensor([-0.2, 0.3, 0.0, -0.4, 0.2, -0.1, -0.5, 0.7])
        embedding = BinaryTrainingEmbedding.from_pretrained(
            torch.stack((row, row)), freeze=False, padding_idx=0,
        )
        ids = torch.tensor([[0, 1]])
        packed = PackedBinaryEmbedding.from_weight(embedding.weight)
        self.assertEqual(packed.packed_weight.tolist(), [[150], [150]])
        self.assertEqual(token_embedding_storage_bytes(packed), 2)
        torch.testing.assert_close(
            packed(ids), torch.tensor([[[0.] * 8, [-1., 1., 1., -1., 1., -1., -1., 1.]]]),
        )
        torch.testing.assert_close(packed(ids), embedding(ids), rtol=0, atol=0)
        embedding(ids).sum().backward()
        torch.testing.assert_close(embedding.weight.grad, torch.tensor([[0.] * 8, [1.] * 8]))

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

    def test_all_seven_linear_weights_are_binary(self):
        for name in BINARY_LAYER_NAMES:
            layer = getattr(self.model, name)
            self.assertIsInstance(layer, BinaryLinear)
            self.assertEqual(layer.weight.dtype, torch.float32)
            self.assertEqual(layer.bias.dtype, torch.float32)
            binary = layer.binarized_weight()
            self.assertTrue(((binary == -1) | (binary == 1)).all())

    def test_new_binary_layers_start_from_fp32_and_receive_ste_gradients(self):
        model, source = build_bnn_from_fp32_checkpoint(FP32_CHECKPOINT)
        weights = source["model_state_dict"]
        for name, source_name in (
            ("out_proj", "encoder.self_attn.out_proj"),
            ("linear1", "encoder.linear1"),
            ("linear2", "encoder.linear2"),
            ("classifier", "classifier"),
        ):
            layer = getattr(model, name)
            torch.testing.assert_close(layer.weight, weights[f"{source_name}.weight"].clamp(-1, 1))
            torch.testing.assert_close(layer.bias, weights[f"{source_name}.bias"])

        ids = torch.tensor([[2, 3, 4], [5, 6, 7]])
        model.eval()
        nn.functional.cross_entropy(model(ids), torch.tensor([0, 1])).backward()
        for name in BINARY_LAYER_NAMES:
            grad = getattr(model, name).weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)

    def test_checkpoint_uses_its_saved_binary_layer_scope(self):
        ids = torch.tensor([[2, 3, 4]])
        with TemporaryDirectory() as directory, torch.inference_mode():
            checkpoint = Path(directory) / "bnn.pt"
            for layers in (QKV_LAYER_NAMES, BINARY_LAYER_NAMES):
                with self.subTest(layers=layers):
                    model = BNNSentimentTransformer(binary_layers=layers).eval()
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "binarization_config": {"binary_layers": list(layers)},
                    }, checkpoint)
                    restored, _ = load_bnn_checkpoint(checkpoint)
                    self.assertEqual(restored.binary_layers, layers)
                    torch.testing.assert_close(restored(ids), model(ids))
                    for name in BINARY_LAYER_NAMES:
                        self.assertIsInstance(getattr(restored, name), BinaryLinear if name in layers else nn.Linear)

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
