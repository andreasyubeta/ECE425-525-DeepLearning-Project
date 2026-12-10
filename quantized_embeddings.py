"""Weight-only token lookups with the same shape and padding as nn.Embedding."""

import torch
from torch import nn

from data.preprocessing import PAD_ID


def _quantize_int8(weight):
    scale = weight.abs().amax(dim=-1, keepdim=True) / 127.0
    values = (weight / scale.clamp_min(torch.finfo(weight.dtype).tiny)).round().clamp(-127, 127)
    return values, scale


def _zero_padding(rows, ids):
    return rows.masked_fill(ids.eq(PAD_ID).unsqueeze(-1), 0.0)


class Int8TrainingEmbedding(nn.Embedding):
    """Use 8-bit rows in forward and pass gradients to their FP32 source rows."""

    def forward(self, ids):
        rows = super().forward(ids)
        with torch.no_grad():
            values, scale = _quantize_int8(rows)
            decoded = values * scale
        return _zero_padding(decoded + (rows - rows.detach()), ids)


class PackedInt8Embedding(nn.Module):
    """Store signed bytes and one FP32 symmetric scale per token."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("packed_weight", torch.empty(num_embeddings, embedding_dim, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(num_embeddings, 1, dtype=torch.float32))

    @classmethod
    @torch.no_grad()
    def from_weight(cls, weight):
        model = cls(*weight.shape).to(weight.device)
        values, scale = _quantize_int8(weight)
        model.packed_weight.copy_(values)
        model.scale.copy_(scale)
        return model

    def forward(self, ids):
        return _zero_padding(self.packed_weight[ids].float() * self.scale[ids], ids)


class PackedBinaryEmbedding(nn.Module):
    """Store eight signs per byte, with a set bit representing +1."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        if embedding_dim % 8:
            raise ValueError("Binary embedding width must be a multiple of eight.")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "packed_weight", torch.empty(num_embeddings, embedding_dim // 8, dtype=torch.uint8)
        )
        self.register_buffer("_shifts", torch.arange(8, dtype=torch.uint8), persistent=False)

    @classmethod
    @torch.no_grad()
    def from_weight(cls, weight):
        model = cls(*weight.shape).to(weight.device)
        bits = weight.ge(0).unflatten(-1, (-1, 8)).to(torch.uint8)
        model.packed_weight.copy_((bits << model._shifts).sum(dim=-1))
        return model

    def forward(self, ids):
        packed = self.packed_weight[ids].unsqueeze(-1)
        bits = ((packed >> self._shifts) & 1).flatten(-2)
        return _zero_padding(bits.float().mul_(2).sub_(1), ids)


def token_embedding_storage_bytes(embedding):
    """Count the serialized tensor payload for a token lookup."""
    return sum(tensor.numel() * tensor.element_size() for tensor in embedding.state_dict().values())
