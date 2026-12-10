"""Behavior checks for the INT8 transformer and Streamlit-facing tensors."""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FP32_DIR = PROJECT_ROOT / "FP-32"
if str(FP32_DIR) not in sys.path:
    sys.path.insert(0, str(FP32_DIR))

from model import FP32SentimentTransformer  # noqa: E402

# Replace FP32/model.py import path before importing this directory's model.
sys.path.remove(str(FP32_DIR))
sys.modules.pop("model", None)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import (  # noqa: E402
    EMBED_DIM,
    FF_DIM,
    HEAD_DIM,
    NUM_HEADS,
    INT8SentimentTransformer,
    quantize_dynamic_int8,
)
from quantized_embeddings import Int8TrainingEmbedding, PackedInt8Embedding, token_embedding_storage_bytes


class INT8ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        fp32 = FP32SentimentTransformer(dropout=0.0).eval()
        self.fp32 = fp32
        self.float_equivalent = INT8SentimentTransformer(dropout=0.0).eval()
        self.float_equivalent.load_from_fp32_state_dict(fp32.state_dict())
        self.int8 = quantize_dynamic_int8(self.float_equivalent).eval()
        self.ids = torch.tensor([[2, 3, 4, 0], [4, 5, 6, 7]], dtype=torch.long)

    def test_unquantized_explicit_attention_matches_fp32(self):
        with torch.no_grad():
            expected = self.fp32(self.ids)
            actual = self.float_equivalent(self.ids)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_all_explicit_linear_layers_are_dynamic_int8(self):
        dynamic_linear = torch.ao.nn.quantized.dynamic.Linear
        for name in ("q_proj", "k_proj", "v_proj", "out_proj", "linear1", "linear2", "classifier"):
            with self.subTest(layer=name):
                module = getattr(self.int8, name)
                self.assertIsInstance(module, dynamic_linear)
                self.assertEqual(module.weight().dtype, torch.qint8)

    def test_streamlit_outputs_have_expected_shapes(self):
        with torch.no_grad():
            output = self.int8.forward_with_intermediates(self.ids)
        batch, tokens = self.ids.shape
        self.assertEqual(output.logits.shape, (batch, 2))
        self.assertEqual(output.probabilities.shape, (batch, 2))
        self.assertEqual(output.prediction.shape, (batch,))
        self.assertEqual(output.confidence.shape, (batch,))
        self.assertEqual(output.attention_weights.shape, (batch, NUM_HEADS, tokens, tokens))
        self.assertEqual(output.q.shape, (batch, NUM_HEADS, tokens, HEAD_DIM))
        self.assertEqual(output.k.shape, (batch, NUM_HEADS, tokens, HEAD_DIM))
        self.assertEqual(output.v.shape, (batch, NUM_HEADS, tokens, HEAD_DIM))
        self.assertEqual(output.ffn_hidden.shape, (batch, tokens, FF_DIM))
        self.assertEqual(output.encoded_tokens.shape, (batch, tokens, EMBED_DIM))
        self.assertEqual(output.sentence_features.shape, (batch, EMBED_DIM))
        torch.testing.assert_close(output.probabilities.sum(dim=-1), torch.ones(batch))

    def test_quantized_logits_are_close_to_float_equivalent(self):
        with torch.no_grad():
            float_logits = self.float_equivalent(self.ids)
            int8_logits = self.int8(self.ids)
        self.assertTrue(torch.isfinite(int8_logits).all())
        # Dynamic INT8 introduces rounding error, so use a practical tolerance.
        torch.testing.assert_close(int8_logits, float_logits, rtol=0.08, atol=0.08)

    def test_right_padding_does_not_change_prediction(self):
        short = torch.tensor([[2, 3, 4]], dtype=torch.long)
        padded = torch.tensor([[2, 3, 4] + [0] * 29], dtype=torch.long)
        with torch.no_grad():
            torch.testing.assert_close(self.int8(short), self.int8(padded), rtol=1e-5, atol=1e-5)

    def test_trainable_int8_lookup_matches_packed_rows_and_backpropagates(self):
        embedding = Int8TrainingEmbedding.from_pretrained(
            torch.tensor([[2.0, -3.0], [0.0, 0.0], [0.3, -0.7]]), freeze=False, padding_idx=0,
        )
        ids = torch.tensor([0, 1, 2])
        packed = PackedInt8Embedding.from_weight(embedding.weight)
        torch.testing.assert_close(packed(ids), embedding(ids), rtol=0, atol=0)
        torch.testing.assert_close(packed(ids)[:2], torch.zeros(2, 2))
        self.assertEqual(packed.packed_weight.dtype, torch.int8)
        self.assertEqual(token_embedding_storage_bytes(packed), 3 * (2 + 4))
        embedding(ids).sum().backward()
        torch.testing.assert_close(embedding.weight.grad, torch.tensor([[0., 0.], [1., 1.], [1., 1.]]))


if __name__ == "__main__":
    unittest.main()
