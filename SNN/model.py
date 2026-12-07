"""Temporal, softmax-free spiking Transformer for SST-2."""

from __future__ import annotations

from dataclasses import dataclass
import math

import snntorch as snn
from snntorch import surrogate
import torch
from torch import Tensor, nn

from data.preprocessing import MAX_LENGTH, PAD_ID, VOCAB_SIZE

CURRENT_GAIN = 0.65
NORM_EPS = 0.02
RESIDUAL_GAIN = 0.5
MAX_TIMESTEPS = 16


@dataclass(frozen=True)
class NeuronSettings:
    timesteps: int = 4
    threshold: float = 1.0
    beta: float = 0.9

    def __post_init__(self):
        if type(self.timesteps) is not int or not 1 <= self.timesteps <= MAX_TIMESTEPS:
            raise ValueError(f"Timesteps must be an integer from 1 to {MAX_TIMESTEPS}.")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Firing threshold must be finite and positive.")
        if not 0 <= self.beta <= 1:
            raise ValueError("Membrane decay beta must be between 0 and 1.")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    max_length: int = MAX_LENGTH
    embed_dim: int = 64
    num_heads: int = 4
    ff_dim: int = 128
    num_layers: int = 2
    surrogate_slope: float = 3.0
    neurons: NeuronSettings = NeuronSettings()

    def __post_init__(self):
        dimensions = self.vocab_size, self.max_length, self.embed_dim, self.num_heads, self.ff_dim, self.num_layers
        if any(type(size) is not int or size < 1 for size in dimensions):
            raise ValueError("Model dimensions must be positive integers.")
        if not 2 <= self.vocab_size <= VOCAB_SIZE or self.max_length > MAX_LENGTH:
            raise ValueError("Vocabulary size or sequence length exceeds shared tokenizer limits.")
        if self.embed_dim % self.num_heads:
            raise ValueError("Embedding dimension must be divisible by the number of heads.")
        if not math.isfinite(self.surrogate_slope) or self.surrogate_slope <= 0:
            raise ValueError("Surrogate slope must be finite and positive.")


def make_lif(config: ModelConfig) -> snn.Leaky:
    return snn.Leaky(
        beta=config.neurons.beta,
        threshold=config.neurons.threshold,
        spike_grad=surrogate.fast_sigmoid(slope=config.surrogate_slope),
        reset_mechanism="subtract",
        reset_delay=False,
    )


def emit(neuron, current, mask, name, activity):
    """Mask padded tokens around snnTorch's temporal update."""
    spikes, membrane = neuron(current.masked_fill(~mask, 0))
    if activity is not None:
        activity.record(name, spikes, membrane)
    return spikes


class SpikeActivity:
    """Collect small reductions for training or detached CPU histories for inspection."""

    def __init__(self, mask: Tensor, *, detailed: bool = False, differentiable: bool = False):
        self.valid_tokens = mask.sum()
        self.detailed = detailed
        self.differentiable = differentiable
        self.features: dict[str, int] = {}
        self.counts: dict[str, list[Tensor]] = {}
        self.spikes: dict[str, list[Tensor]] = {}
        self.membranes: dict[str, list[Tensor]] = {}
        self.attention: dict[str, list[Tensor]] = {}

    def record(self, name: str, spikes: Tensor, membrane: Tensor | None = None):
        self.features[name] = spikes.shape[-1]
        counted = spikes if self.differentiable else spikes.detach()
        self.counts.setdefault(name, []).append(counted.sum())
        if self.detailed and membrane is not None:
            self.spikes.setdefault(name, []).append(spikes.detach().cpu())
            self.membranes.setdefault(name, []).append(membrane.detach().cpu())

    def totals(self) -> tuple[Tensor, Tensor]:
        """Return total spikes and opportunities in matching stage order."""
        counts = torch.stack([torch.stack(series).sum() for series in self.counts.values()])
        widths = self.valid_tokens.new_tensor([
            self.features[name] * len(series) for name, series in self.counts.items()
        ])
        return counts, widths * self.valid_tokens

    def telemetry(self) -> dict:
        counts, opportunities = self.totals()
        return {
            "spikes": {name: torch.stack(series) for name, series in self.spikes.items()},
            "membranes": {name: torch.stack(series) for name, series in self.membranes.items()},
            "attention": {name: torch.stack(series) for name, series in self.attention.items()},
            "stage_activity": {
                name: {"spikes": int(count), "opportunities": int(possible)}
                for name, count, possible in zip(self.counts, counts.cpu(), opportunities.cpu())
            },
            # The final representation aliases the last block output.
            "spikes_per_timestep": torch.stack([
                torch.stack(series) for name, series in self.counts.items() if name != "Final representation"
            ]).sum(dim=0).cpu(),
        }


class SpikingSelfAttention(nn.Module):
    """Compute co-activations [B,H,N,N] from binary Q/K/V [B,H,N,D/H]."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embed_dim
        self.heads = config.num_heads
        self.head_dim = dim // self.heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.projection_norms = nn.ModuleList(nn.LayerNorm(dim, eps=NORM_EPS) for _ in range(3))
        self.qkv_neurons = nn.ModuleList(make_lif(config) for _ in range(3))
        self.attention_norm = nn.LayerNorm(dim, eps=NORM_EPS)
        self.attention_neuron = make_lif(config)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, spikes, mask, token_count, name, activity):
        projections = []
        currents = self.qkv(spikes).chunk(3, dim=-1)
        for label, current, norm, neuron in zip("QKV", currents, self.projection_norms, self.qkv_neurons):
            projected = emit(neuron, CURRENT_GAIN * norm(current), mask, f"{name} / {label}", activity)
            projections.append(projected.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2))
        q, k, v = projections
        coactivation = q @ k.transpose(-1, -2)
        if activity is not None and activity.detailed:
            activity.attention.setdefault(name, []).append(coactivation.detach().cpu())

        scale = (math.sqrt(self.head_dim) * token_count.unsqueeze(1)).reciprocal()
        context = ((coactivation @ v) * scale).transpose(1, 2).flatten(-2)
        attended = emit(
            self.attention_neuron, CURRENT_GAIN * self.attention_norm(context),
            mask, f"{name} / Attention context", activity,
        )
        return self.output(attended)


class SpikingEncoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embed_dim
        self.attention = SpikingSelfAttention(config)
        self.attention_norm = nn.LayerNorm(dim, eps=NORM_EPS)
        self.attention_neuron = make_lif(config)
        self.ffn_up = nn.Linear(dim, config.ff_dim, bias=False)
        self.ffn_hidden_norm = nn.LayerNorm(config.ff_dim, eps=NORM_EPS)
        self.ffn_hidden_neuron = make_lif(config)
        self.ffn_down = nn.Linear(config.ff_dim, dim, bias=False)
        self.ffn_out_norm = nn.LayerNorm(dim, eps=NORM_EPS)
        self.ffn_out_neuron = make_lif(config)

    def forward(self, spikes, mask, token_count, name, activity):
        attention = self.attention(spikes, mask, token_count, name, activity)
        # Add shortcuts to synaptic current before thresholding.
        current = CURRENT_GAIN * self.attention_norm(attention) + RESIDUAL_GAIN * spikes
        attended = emit(self.attention_neuron, current, mask, f"{name} / Attention output", activity)
        hidden = emit(
            self.ffn_hidden_neuron, CURRENT_GAIN * self.ffn_hidden_norm(self.ffn_up(attended)),
            mask, f"{name} / FFN hidden", activity,
        )
        current = CURRENT_GAIN * self.ffn_out_norm(self.ffn_down(hidden)) + RESIDUAL_GAIN * attended
        return emit(self.ffn_out_neuron, current, mask, f"{name} / FFN output", activity)


class SNNSentimentTransformer(nn.Module):
    """Accept token IDs [B,N] and return sentiment logits [B,2]."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.neuron_settings = config.neurons
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_length, config.embed_dim)
        nn.init.normal_(self.token_embedding.weight, std=0.06)
        nn.init.zeros_(self.token_embedding.weight[PAD_ID].detach())
        nn.init.normal_(self.position_embedding.weight, std=0.005)
        # Spread the bias currents so features begin integrating at different
        # distances from the firing threshold.
        self.input_bias = nn.Parameter(torch.linspace(0.05, 0.9, config.embed_dim))
        self.input_neuron = make_lif(config)
        self.blocks = nn.ModuleList(SpikingEncoderBlock(config) for _ in range(config.num_layers))
        self.classifier = nn.Linear(2 * config.embed_dim, 2)

    def configure_neurons(self, settings: NeuronSettings) -> None:
        """Update only snnTorch configuration buffers, outside any active forward."""
        for neuron in self.modules():
            if isinstance(neuron, snn.Leaky):
                neuron.beta.fill_(settings.beta)
                neuron.threshold.fill_(settings.threshold)
        self.neuron_settings = settings

    def forward(self, input_ids: Tensor, *, activity: SpikeActivity | None = None) -> Tensor:
        logits, _ = self._simulate(input_ids, activity)
        return logits

    @torch.no_grad()
    def forward_with_intermediates(self, input_ids: Tensor) -> dict:
        activity = SpikeActivity(input_ids.ne(PAD_ID), detailed=True)
        logits, temporal_logits = self._simulate(input_ids, activity)
        return {
            "logits": logits.detach().cpu(),
            "temporal_logits": temporal_logits.detach().cpu(),
            **activity.telemetry(),
        }

    def _simulate(self, input_ids, activity):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.max_length:
            raise ValueError(f"Expected token IDs [B,N] with 1 <= N <= {self.config.max_length}.")
        mask = input_ids.ne(PAD_ID).unsqueeze(-1)
        token_count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(self.token_embedding.weight.dtype)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        embedding = self.token_embedding(input_ids) + self.position_embedding(positions)
        current = embedding + self.input_bias
        pooled = []
        try:
            for _ in range(self.neuron_settings.timesteps):
                input_spikes = emit(self.input_neuron, current, mask, "Input encoder", activity)
                spikes = input_spikes
                for index, block in enumerate(self.blocks, 1):
                    spikes = block(spikes, mask, token_count, f"Layer {index}", activity)
                if activity is not None:
                    activity.record("Final representation", spikes)
                # Give the readout a direct path to lexical spikes alongside the
                # contextual spikes, and pool both branches over valid tokens.
                counts = torch.cat((spikes.sum(dim=1), input_spikes.sum(dim=1)), dim=-1)
                pooled.append(counts / token_count.squeeze(1))

            history = torch.stack(pooled)
            if activity is not None and activity.detailed:
                steps = torch.arange(1, len(pooled) + 1, device=history.device).view(-1, 1, 1)
                temporal_logits = self.classifier(history.cumsum(dim=0) / steps)
                return self.classifier(history.mean(dim=0)), temporal_logits
            return self.classifier(history.mean(dim=0)), None
        finally:
            # snnTorch initializes empty memories to zero on the next step. Dropping
            # the module's references here also releases its hold on the BPTT graph.
            for neuron in self.modules():
                if isinstance(neuron, snn.Leaky):
                    neuron.mem = neuron.mem.new_empty(0)
                    neuron.reset = None
