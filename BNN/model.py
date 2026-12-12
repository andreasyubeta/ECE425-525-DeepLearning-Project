"""Binary-weight transformer variant for the SST-2 project.

The BNN keeps the FP32 baseline's dimensions. The token lookup and seven
linear layers use binary weights while latent training parameters stay FP32.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import MAX_LENGTH, PAD_ID, VOCAB_SIZE
from quantized_embeddings import PackedBinaryEmbedding


EMBED_DIM = 64
NUM_HEADS = 2
HEAD_DIM = EMBED_DIM // NUM_HEADS
FF_DIM = 128
NUM_CLASSES = 2
QKV_LAYER_NAMES = ("q_proj", "k_proj", "v_proj")
BINARY_LAYER_NAMES = (*QKV_LAYER_NAMES, "out_proj", "linear1", "linear2", "classifier")
STE_CLIP_VALUE = 1.0


class _BinarySignSTE(torch.autograd.Function):
    """BinaryConnect-style sign in forward, clipped straight-through gradient.

    Forward follows the report exactly: values >= 0 map to +1, values < 0 map
    to -1. Backward approximates d sign(w) / dw as 1 within [-clip, clip] and
    0 outside that interval.
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor, clip_value: float) -> torch.Tensor:
        ctx.save_for_backward(weight)
        ctx.clip_value = float(clip_value)
        one = torch.ones((), dtype=weight.dtype, device=weight.device)
        return torch.where(weight >= 0, one, -one)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (weight,) = ctx.saved_tensors
        mask = weight.abs().le(ctx.clip_value).to(dtype=grad_output.dtype)
        return grad_output * mask, None


def binary_sign_ste(weight: torch.Tensor, clip_value: float = STE_CLIP_VALUE) -> torch.Tensor:
    return _BinarySignSTE.apply(weight, clip_value)


class BinaryTrainingEmbedding(nn.Embedding):
    """Present binary token rows to the encoder and train the latent FP32 rows."""

    def forward(self, ids):
        rows = binary_sign_ste(super().forward(ids))
        return rows.masked_fill(ids.eq(self.padding_idx).unsqueeze(-1), 0.0)


class BinaryLinear(nn.Module):
    """Linear layer whose weight is binary in forward but FP32 when optimized."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / fan_in ** 0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def binarized_weight(self) -> torch.Tensor:
        """Return the exact {-1,+1} weight used by the current forward pass."""
        return binary_sign_ste(self.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.binarized_weight(), self.bias)


@dataclass
class BNNOutputs:
    logits: torch.Tensor
    probabilities: torch.Tensor
    prediction: torch.Tensor
    confidence: torch.Tensor
    attention_weights: torch.Tensor | None = None
    q: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    ffn_hidden: torch.Tensor | None = None
    encoded_tokens: torch.Tensor | None = None
    sentence_features: torch.Tensor | None = None
    binary_q_weights: torch.Tensor | None = None
    binary_k_weights: torch.Tensor | None = None
    binary_v_weights: torch.Tensor | None = None

    def as_dict(self) -> dict[str, torch.Tensor | None]:
        return {
            "logits": self.logits,
            "probabilities": self.probabilities,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "attention_weights": self.attention_weights,
            "q": self.q,
            "k": self.k,
            "v": self.v,
            "ffn_hidden": self.ffn_hidden,
            "encoded_tokens": self.encoded_tokens,
            "sentence_features": self.sentence_features,
            "binary_q_weights": self.binary_q_weights,
            "binary_k_weights": self.binary_k_weights,
            "binary_v_weights": self.binary_v_weights,
        }


class BNNSentimentTransformer(nn.Module):
    """FP32 baseline architecture with binary linear weights."""

    def __init__(self, dropout: float = 0.1, *, binary_layers=BINARY_LAYER_NAMES) -> None:
        super().__init__()
        self.binary_layers = tuple(binary_layers)
        if self.binary_layers not in (QKV_LAYER_NAMES, BINARY_LAYER_NAMES):
            raise ValueError("BNN must binarize Q/K/V or all seven linear layers.")
        self.dropout_probability = float(dropout)

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE, EMBED_DIM, padding_idx=PAD_ID, dtype=torch.float32
        )
        self.position_embedding = nn.Embedding(MAX_LENGTH, EMBED_DIM, dtype=torch.float32)
        self.embedding_dropout = nn.Dropout(dropout)

        self.q_proj = BinaryLinear(EMBED_DIM, EMBED_DIM)
        self.k_proj = BinaryLinear(EMBED_DIM, EMBED_DIM)
        self.v_proj = BinaryLinear(EMBED_DIM, EMBED_DIM)

        def linear(name, in_features, out_features):
            if name in self.binary_layers:
                return BinaryLinear(in_features, out_features)
            return nn.Linear(in_features, out_features, dtype=torch.float32)

        self.out_proj = linear("out_proj", EMBED_DIM, EMBED_DIM)
        self.attention_dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(EMBED_DIM, dtype=torch.float32)

        self.linear1 = linear("linear1", EMBED_DIM, FF_DIM)
        self.activation = nn.ReLU()
        self.ffn_dropout = nn.Dropout(dropout)
        self.linear2 = linear("linear2", FF_DIM, EMBED_DIM)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(EMBED_DIM, dtype=torch.float32)

        self.classifier = linear("classifier", EMBED_DIM, NUM_CLASSES)

    @staticmethod
    def _validate_input(input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long integer token IDs.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length].")
        batch_size, sequence_length = input_ids.shape
        if batch_size == 0 or not 1 <= sequence_length <= MAX_LENGTH:
            raise ValueError("Provide a nonempty batch with 1 to 32 tokens per input.")
        if ((input_ids < 0) | (input_ids >= VOCAB_SIZE)).any():
            raise ValueError("Token IDs must be between 0 and 5999 inclusive.")
        padding_mask = input_ids.eq(PAD_ID)
        if padding_mask.all(dim=1).any():
            raise ValueError("Each input must contain at least one non-padding token.")
        return padding_mask

    def load_from_fp32_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Map the trained FP32 TransformerEncoderLayer checkpoint into this model."""
        required = {
            "token_embedding.weight", "position_embedding.weight",
            "encoder.self_attn.in_proj_weight", "encoder.self_attn.in_proj_bias",
            "encoder.self_attn.out_proj.weight", "encoder.self_attn.out_proj.bias",
            "encoder.linear1.weight", "encoder.linear1.bias",
            "encoder.linear2.weight", "encoder.linear2.bias",
            "encoder.norm1.weight", "encoder.norm1.bias",
            "encoder.norm2.weight", "encoder.norm2.bias",
            "classifier.weight", "classifier.bias",
        }
        missing = sorted(required.difference(state_dict))
        if missing:
            raise KeyError(f"FP32 checkpoint is missing required tensors: {missing}")

        q_w, k_w, v_w = state_dict["encoder.self_attn.in_proj_weight"].chunk(3, dim=0)
        q_b, k_b, v_b = state_dict["encoder.self_attn.in_proj_bias"].chunk(3, dim=0)
        mapped = {
            "token_embedding.weight": state_dict["token_embedding.weight"],
            "position_embedding.weight": state_dict["position_embedding.weight"],
            "q_proj.weight": q_w, "q_proj.bias": q_b,
            "k_proj.weight": k_w, "k_proj.bias": k_b,
            "v_proj.weight": v_w, "v_proj.bias": v_b,
            "out_proj.weight": state_dict["encoder.self_attn.out_proj.weight"],
            "out_proj.bias": state_dict["encoder.self_attn.out_proj.bias"],
            "linear1.weight": state_dict["encoder.linear1.weight"],
            "linear1.bias": state_dict["encoder.linear1.bias"],
            "linear2.weight": state_dict["encoder.linear2.weight"],
            "linear2.bias": state_dict["encoder.linear2.bias"],
            "norm1.weight": state_dict["encoder.norm1.weight"],
            "norm1.bias": state_dict["encoder.norm1.bias"],
            "norm2.weight": state_dict["encoder.norm2.weight"],
            "norm2.bias": state_dict["encoder.norm2.bias"],
            "classifier.weight": state_dict["classifier.weight"],
            "classifier.bias": state_dict["classifier.bias"],
        }
        self.load_state_dict(mapped, strict=True)

    def clamp_binary_parameters_(self) -> None:
        """Keep latent binary weights inside the STE pass-through range."""
        with torch.no_grad():
            for name in self.binary_layers:
                getattr(self, name).weight.clamp_(-STE_CLIP_VALUE, STE_CLIP_VALUE)
            if isinstance(self.token_embedding, BinaryTrainingEmbedding):
                self.token_embedding.weight.clamp_(-STE_CLIP_VALUE, STE_CLIP_VALUE)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.reshape(batch_size, sequence_length, NUM_HEADS, HEAD_DIM).transpose(1, 2).contiguous()

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, sequence_length, _ = tensor.shape
        return tensor.transpose(1, 2).contiguous().reshape(batch_size, sequence_length, EMBED_DIM)

    def binary_weights(self) -> dict[str, torch.Tensor]:
        return {
            "q": self.q_proj.binarized_weight(),
            "k": self.k_proj.binarized_weight(),
            "v": self.v_proj.binarized_weight(),
        }

    def _forward_impl(self, input_ids: torch.Tensor, collect: bool) -> BNNOutputs:
        padding_mask = self._validate_input(input_ids)
        batch_size, sequence_length = input_ids.shape

        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        # Zero padding queries before projections so right-padding does not change
        # the valid-token representations or their binary-projection statistics.
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attention_scores = torch.matmul(q, k.transpose(-2, -1)) / (HEAD_DIM ** 0.5)
        attention_scores = attention_scores.masked_fill(
            padding_mask[:, None, None, :], float("-inf")
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_output = torch.matmul(self.attention_dropout(attention_weights), v)
        attention_output = self.out_proj(self._merge_heads(attention_output))

        x = self.norm1(x + self.dropout1(attention_output))
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        ffn_hidden = self.activation(self.linear1(x))
        ffn_hidden = ffn_hidden.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        ffn_output = self.linear2(self.ffn_dropout(ffn_hidden))
        x = self.norm2(x + self.dropout2(ffn_output))
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        valid_tokens = (~padding_mask).unsqueeze(-1).to(dtype=x.dtype)
        sentence_features = (x * valid_tokens).sum(dim=1) / valid_tokens.sum(dim=1)
        logits = self.classifier(sentence_features)
        probabilities = torch.softmax(logits, dim=-1)
        confidence, prediction = probabilities.max(dim=-1)

        weights = self.binary_weights() if collect else {"q": None, "k": None, "v": None}
        return BNNOutputs(
            logits=logits,
            probabilities=probabilities,
            prediction=prediction,
            confidence=confidence,
            attention_weights=attention_weights if collect else None,
            q=q if collect else None,
            k=k if collect else None,
            v=v if collect else None,
            ffn_hidden=ffn_hidden if collect else None,
            encoded_tokens=x if collect else None,
            sentence_features=sentence_features if collect else None,
            binary_q_weights=weights["q"],
            binary_k_weights=weights["k"],
            binary_v_weights=weights["v"],
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(input_ids, collect=False).logits

    def forward_with_intermediates(self, input_ids: torch.Tensor) -> BNNOutputs:
        return self._forward_impl(input_ids, collect=True)


def validate_source_config(checkpoint: dict[str, Any]) -> None:
    config = checkpoint.get("model_config", {})
    expected = {
        "vocab_size": VOCAB_SIZE,
        "max_length": MAX_LENGTH,
        "embed_dim": EMBED_DIM,
        "num_heads": NUM_HEADS,
        "ff_dim": FF_DIM,
        "num_layers": 1,
        "num_classes": NUM_CLASSES,
    }
    for name, value in expected.items():
        if name in config and config[name] != value:
            raise ValueError(f"FP32 checkpoint {name}={config[name]} does not match BNN model {value}.")


def build_bnn_from_fp32_checkpoint(checkpoint_path: str | Path) -> tuple[BNNSentimentTransformer, dict[str, Any]]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    validate_source_config(checkpoint)
    model = BNNSentimentTransformer(
        dropout=float(checkpoint.get("model_config", {}).get("dropout", 0.1))
    )
    model.load_from_fp32_state_dict(checkpoint["model_state_dict"])
    model.clamp_binary_parameters_()
    return model, checkpoint


def load_bnn_checkpoint(checkpoint_path: str | Path) -> tuple[BNNSentimentTransformer, dict[str, Any]]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    binarization = checkpoint.get("binarization_config", {})
    model = BNNSentimentTransformer(
        dropout=float(config.get("dropout", 0.1)),
        binary_layers=binarization.get("binary_layers", QKV_LAYER_NAMES),
    )
    state = checkpoint["model_state_dict"]
    if "token_embedding.packed_weight" in state:
        model.token_embedding = PackedBinaryEmbedding(VOCAB_SIZE, EMBED_DIM)
    model.load_state_dict(state, strict=True)
    model.clamp_binary_parameters_()
    model.eval()
    return model, checkpoint
