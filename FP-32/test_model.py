# Purpose:
# Verify FP32 forward/backward behavior, precision, padding, and input validation.
# Run with: python3 -m unittest discover -s FP-32 -v

import unittest

import torch
from torch import nn

from model import FP32SentimentTransformer, MAX_LENGTH, Vocabulary


class SentimentTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = FP32SentimentTransformer(dropout=0.0)

    def test_backward_and_optimizer_update(self) -> None:
        # A real backward pass verifies that the connected modules are trainable.
        ids = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.long)
        labels = torch.tensor([0, 1], dtype=torch.long)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        original_weights = self.model.classifier.weight.detach().clone()
        logits = self.model(ids)
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(logits.dtype, torch.float32)
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertEqual(parameter.grad.dtype, torch.float32)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(original_weights, self.model.classifier.weight))

    def test_right_padding_does_not_change_predictions(self) -> None:
        # This exercises both the attention mask and masked sentence pooling.
        self.model.eval()
        short = torch.tensor([[2, 3, 4]], dtype=torch.long)
        padded = torch.tensor([[2, 3, 4] + [0] * 29], dtype=torch.long)
        with torch.no_grad():
            torch.testing.assert_close(self.model(short), self.model(padded))

    def test_fp32_with_different_default_dtype_and_outer_autocast(self) -> None:
        # Explicit FP32 layer construction must override a caller's FP64 default.
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            model = FP32SentimentTransformer()
        finally:
            torch.set_default_dtype(previous_dtype)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        ids = torch.tensor([[2, 3]], dtype=torch.long)
        activations = []
        # Hooks inspect intermediate output without changing the forward code.
        hook = model.encoder.register_forward_hook(
            lambda module, inputs, output: activations.append(output.dtype)
        )
        try:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits = model(ids)
        finally:
            hook.remove()
        self.assertEqual(activations, [torch.float32])
        self.assertEqual(logits.dtype, torch.float32)

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            (torch.ones(1, 2), TypeError),
            (torch.ones(2, dtype=torch.long), ValueError),
            (torch.ones(1, 33, dtype=torch.long), ValueError),
            (torch.ones(1, 0, dtype=torch.long), ValueError),
            (torch.ones(0, 3, dtype=torch.long), ValueError),
            (torch.zeros(1, 2, dtype=torch.long), ValueError),
            (torch.tensor([[6000]]), ValueError),
            (torch.tensor([[-1]]), ValueError),
        ]
        for ids, error in cases:
            with self.subTest(shape=ids.shape, dtype=ids.dtype):
                with self.assertRaises(error):
                    self.model(ids)

    def test_intermediates_preserve_logits_and_mask_padding(self):
        self.model.eval()
        ids = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.long)
        with torch.inference_mode():
            expected = self.model(ids)
            output = self.model.forward_with_intermediates(ids)
        torch.testing.assert_close(output["logits"], expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(output["attention_weights"].shape, (2, 2, 3, 3))
        self.assertEqual(output["q"].shape, (2, 2, 3, 32))
        self.assertEqual(output["ffn_hidden"].shape, (2, 3, 128))
        self.assertEqual(output["attention_weights"][0, :, :, 2].count_nonzero(), 0)
        torch.testing.assert_close(output["attention_weights"].sum(dim=-1), torch.ones(2, 2, 3))
        self.assertTrue((output["ffn_hidden"] >= 0).all())

    def test_vocabulary_frequency_unknown_padding_and_truncation(self) -> None:
        vocabulary = Vocabulary(["Good good good film", "Bad film"])
        self.assertEqual(vocabulary.token_to_id["good"], 2)
        self.assertEqual(vocabulary.encode("unseen")[:2], [1, 0])
        self.assertEqual(vocabulary.encode("")[:2], [1, 0])
        self.assertEqual(len(vocabulary.encode("good " * 40)), MAX_LENGTH)
        self.assertNotIn(0, vocabulary.encode("good " * 40))
        self.assertEqual(vocabulary.batch_encode(["good", "bad"]).shape, (2, 32))
        with self.assertRaises(ValueError):
            vocabulary.batch_encode([])

        # Select frequent words even when rarer words appeared earlier.
        large = Vocabulary([" ".join(f"word{i}" for i in range(6100)), "popular " * 10])
        self.assertEqual(len(large.token_to_id), 6000)
        self.assertEqual(large.token_to_id["popular"], 2)
        self.assertEqual(large.encode("word6099")[0], 1)


if __name__ == "__main__":
    unittest.main()
