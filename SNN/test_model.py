"""Architectural checks for binary spikes, temporal state and masked attention."""

from dataclasses import replace
import unittest

import snntorch as snn
import torch

from SNN.model import ModelConfig, NeuronSettings, SNNSentimentTransformer, make_lif


class SpikingModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(vocab_size=32, embed_dim=16, ff_dim=32)
        self.model = SNNSentimentTransformer(self.config)
        self.ids = torch.tensor([[2, 3, 4, 0, 0], [8, 9, 0, 0, 0]])

    def test_installed_leaky_integration_strict_threshold_and_immediate_subtraction(self):
        config = replace(self.config, neurons=NeuronSettings(beta=0.5))
        neuron = make_lif(config)
        self.assertIsInstance(neuron, snn.Leaky)
        cases = [(0.5, 0, 0.5), (0.5, 0, 0.75), (0.625, 0, 1.0), (0.75, 1, 0.25), (0, 0, 0.125)]
        for current, expected_spike, expected_membrane in cases:
            spikes, membrane = neuron(torch.tensor([float(current)]))
            self.assertEqual(float(spikes[0]), expected_spike)
            self.assertAlmostEqual(float(membrane[0]), expected_membrane)

    def test_binary_paths_and_attention_coactivation(self):
        result = self.model.forward_with_intermediates(self.ids)
        self.assertEqual(result["logits"].shape, (2, 2))
        for spikes in result["spikes"].values():
            self.assertTrue(((spikes == 0) | (spikes == 1)).all())
            self.assertFalse(spikes.requires_grad)
        layer = "Layer 1"
        q, k, v = [
            result["spikes"][f"{layer} / {name}"].unflatten(-1, (4, 4)).transpose(2, 3)
            for name in "QKV"
        ]
        self.assertEqual(q.shape, (4, 2, 4, 5, 4))
        self.assertEqual(k.shape, q.shape)
        self.assertEqual(v.shape, q.shape)
        attention = result["attention"][layer]
        self.assertEqual(attention.shape, (4, 2, 4, 5, 5))
        torch.testing.assert_close(attention, q @ k.transpose(-1, -2), rtol=0, atol=0)
        self.assertGreater(float(attention.sum()), 0)

    def test_padding_is_excluded_from_attention_pooling_and_activity(self):
        result = self.model.forward_with_intermediates(self.ids)
        trimmed = self.model.forward_with_intermediates(self.ids[:, :3])
        torch.testing.assert_close(result["logits"], trimmed["logits"])
        self.assertEqual(result["stage_activity"], trimmed["stage_activity"])
        for attention in result["attention"].values():
            self.assertEqual(int(attention[0:, 1, :, 2:, :].count_nonzero()), 0)
            self.assertEqual(int(attention[0:, 1, :, :, 2:].count_nonzero()), 0)
        for name, stats in result["stage_activity"].items():
            source = "Layer 2 / FFN output" if name == "Final representation" else name
            spikes = result["spikes"][source]
            self.assertEqual(int(spikes[:, 1, 2:].count_nonzero()), 0)
            self.assertEqual(stats["opportunities"], 4 * 5 * spikes.shape[-1])
            self.assertEqual(stats["spikes"], int(spikes.sum()))
        expected = sum(row["spikes"] for key, row in result["stage_activity"].items() if key != "Final representation")
        self.assertEqual(int(result["spikes_per_timestep"].sum()), expected)

    def test_surrogate_gradients_reach_embeddings_and_attention(self):
        loss = torch.nn.functional.cross_entropy(self.model(self.ids), torch.tensor([0, 1]))
        loss.backward()
        for parameter in (self.model.token_embedding.weight, self.model.blocks[0].attention.qkv.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)

    def test_state_is_temporal_but_cleared_between_forwards(self):
        with torch.no_grad():
            plain = self.model(self.ids)
            first = self.model.forward_with_intermediates(self.ids)
            self.model(torch.tensor([[8, 7, 6]]))
            second = self.model.forward_with_intermediates(self.ids)
        torch.testing.assert_close(plain, first["logits"], rtol=0, atol=0)
        torch.testing.assert_close(first["logits"], first["temporal_logits"][-1])
        torch.testing.assert_close(first["logits"], second["logits"], rtol=0, atol=0)
        membrane = first["membranes"]["Input encoder"]
        self.assertFalse(torch.equal(membrane[0], membrane[1]))
        self.assertTrue(all(neuron.mem.numel() == 0 for neuron in self.model.modules() if isinstance(neuron, snn.Leaky)))

    def test_settings_change_timestep_shape_and_preserve_synaptic_weights(self):
        before = dict((name, value.detach().clone()) for name, value in self.model.named_parameters())
        for timesteps in (1, 8):
            self.model.configure_neurons(NeuronSettings(timesteps=timesteps, threshold=0.75, beta=0.25))
            result = self.model.forward_with_intermediates(self.ids)
            self.assertEqual(result["temporal_logits"].shape, (timesteps, 2, 2))
            self.assertEqual(result["attention"]["Layer 1"].shape[0], timesteps)
        for name, value in self.model.named_parameters():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
