"""INT8 version of the project's SST-2 sentiment transformer.

The model mirrors the trained FP32 architecture, but exposes Q/K/V projections
as explicit Linear modules so they can be dynamically quantized and inspected by
the Streamlit application. The exported token table uses signed bytes and row
scales. Looked-up vectors, positional embeddings and non-Linear math use FP32.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import MAX_LENGTH, PAD_ID, VOCAB_SIZE
from quantized_embeddings import PackedInt8Embedding


EMBED_DIM = 64
NUM_HEADS = 2
HEAD_DIM = EMBED_DIM // NUM_HEADS
FF_DIM = 128
NUM_CLASSES = 2


@dataclass
class INT8Outputs:
    """Outputs needed by inference and the future Streamlit visualizations."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    prediction: torch.Tensor
    confidence: torch.Tensor
    attention_weights: torch.Tensor | None = None  # [B, H, T, T]
    q: torch.Tensor | None = None                  # [B, H, T, HEAD_DIM]
    k: torch.Tensor | None = None                  # [B, H, T, HEAD_DIM]
    v: torch.Tensor | None = None                  # [B, H, T, HEAD_DIM]
    ffn_hidden: torch.Tensor | None = None         # [B, T, FF_DIM], after ReLU
    encoded_tokens: torch.Tensor | None = None     # [B, T, EMBED_DIM]
    sentence_features: torch.Tensor | None = None  # [B, EMBED_DIM]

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
        }


class INT8SentimentTransformer(nn.Module):
    """FP32-equivalent architecture prepared for INT8 Linear quantization.

    The attention calculation is written explicitly instead of using
    nn.MultiheadAttention. This lets q_proj/k_proj/v_proj/out_proj become true
    Linear modules that PyTorch can quantize, and it lets the app collect Q, K,
    V, attention weights, and FFN activations without forward hooks.

    Before quantization, ``load_from_fp32_state_dict`` maps the trained FP32
    checkpoint into this equivalent architecture. The fine-tuning model uses
    fake-quantized token rows. The inference export uses packed token rows and
    qint8 linear weights with FP32 inputs and outputs.
    """

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout_probability = float(dropout)

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE, EMBED_DIM, padding_idx=PAD_ID, dtype=torch.float32
        )
        self.position_embedding = nn.Embedding(
            MAX_LENGTH, EMBED_DIM, dtype=torch.float32
        )
        self.embedding_dropout = nn.Dropout(dropout)

        # Explicit attention projections. These correspond exactly to the three
        # slices of FP32 encoder.self_attn.in_proj_weight / in_proj_bias.
        self.q_proj = nn.Linear(EMBED_DIM, EMBED_DIM, dtype=torch.float32)
        self.k_proj = nn.Linear(EMBED_DIM, EMBED_DIM, dtype=torch.float32)
        self.v_proj = nn.Linear(EMBED_DIM, EMBED_DIM, dtype=torch.float32)
        self.out_proj = nn.Linear(EMBED_DIM, EMBED_DIM, dtype=torch.float32)
        self.attention_dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(EMBED_DIM, dtype=torch.float32)

        self.linear1 = nn.Linear(EMBED_DIM, FF_DIM, dtype=torch.float32)
        self.activation = nn.ReLU()
        self.ffn_dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(FF_DIM, EMBED_DIM, dtype=torch.float32)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(EMBED_DIM, dtype=torch.float32)

        self.classifier = nn.Linear(EMBED_DIM, NUM_CLASSES, dtype=torch.float32)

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
        """Map the existing FP32 TransformerEncoderLayer checkpoint into this model."""
        required = {
            "token_embedding.weight",
            "position_embedding.weight",
            "encoder.self_attn.in_proj_weight",
            "encoder.self_attn.in_proj_bias",
            "encoder.self_attn.out_proj.weight",
            "encoder.self_attn.out_proj.bias",
            "encoder.linear1.weight",
            "encoder.linear1.bias",
            "encoder.linear2.weight",
            "encoder.linear2.bias",
            "encoder.norm1.weight",
            "encoder.norm1.bias",
            "encoder.norm2.weight",
            "encoder.norm2.bias",
            "classifier.weight",
            "classifier.bias",
        }
        missing = sorted(required.difference(state_dict))
        if missing:
            raise KeyError(f"FP32 checkpoint is missing required tensors: {missing}")

        in_proj_weight = state_dict["encoder.self_attn.in_proj_weight"]
        in_proj_bias = state_dict["encoder.self_attn.in_proj_bias"]
        if in_proj_weight.shape != (3 * EMBED_DIM, EMBED_DIM):
            raise ValueError("Unexpected FP32 attention projection shape.")

        q_w, k_w, v_w = in_proj_weight.chunk(3, dim=0)
        q_b, k_b, v_b = in_proj_bias.chunk(3, dim=0)

        mapped = {
            "token_embedding.weight": state_dict["token_embedding.weight"],
            "position_embedding.weight": state_dict["position_embedding.weight"],
            "q_proj.weight": q_w,
            "q_proj.bias": q_b,
            "k_proj.weight": k_w,
            "k_proj.bias": k_b,
            "v_proj.weight": v_w,
            "v_proj.bias": v_b,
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

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return (
            tensor.reshape(batch_size, sequence_length, NUM_HEADS, HEAD_DIM)
            .transpose(1, 2)
            .contiguous()
        )

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, sequence_length, _ = tensor.shape
        return (
            tensor.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, sequence_length, EMBED_DIM)
        )

    def _forward_impl(self, input_ids: torch.Tensor, collect: bool) -> INT8Outputs:
        padding_mask = self._validate_input(input_ids)
        batch_size, sequence_length = input_ids.shape

        # Quantized dynamic Linear modules accept floating input and return
        # floating output, so all surrounding transformer operations remain FP32.
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        # Padding queries are never pooled. Zero them before dynamically quantized
        # Linear layers so their positional embeddings cannot change a batch's
        # runtime activation scale and perturb otherwise-identical valid tokens.
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attention_scores = torch.matmul(q, k.transpose(-2, -1)) / (HEAD_DIM ** 0.5)
        # Mask padded KEYS. Padding queries are excluded later during pooling.
        attention_scores = attention_scores.masked_fill(
            padding_mask[:, None, None, :], float("-inf")
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_for_values = self.attention_dropout(attention_weights)
        attention_output = torch.matmul(attention_for_values, v)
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

        return INT8Outputs(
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
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return raw two-class logits, matching the FP32 model API."""
        return self._forward_impl(input_ids, collect=False).logits

    def forward_with_intermediates(self, input_ids: torch.Tensor) -> INT8Outputs:
        """Return prediction data plus tensors needed by the Streamlit views."""
        return self._forward_impl(input_ids, collect=True)


def configure_quantized_engine() -> str:
    """Select an available CPU backend before creating/restoring packed weights."""
    available = torch.backends.quantized.supported_engines
    current = torch.backends.quantized.engine
    if current != "none" and current in available:
        return current
    for engine in ("x86", "fbgemm", "qnnpack", "onednn"):
        if engine in available:
            torch.backends.quantized.engine = engine
            return engine
    raise RuntimeError("This PyTorch installation has no supported INT8 CPU backend.")


def quantize_dynamic_int8(model: INT8SentimentTransformer) -> INT8SentimentTransformer:
    """Convert every explicit Linear layer to dynamic qint8 for CPU inference.

    PyTorch's eager dynamic quantization API remains convenient for this small
    educational CPU model. It quantizes Linear weights to qint8 and dynamically
    quantizes inputs inside those Linear operations, while keeping module inputs
    and outputs floating point.
    """
    configure_quantized_engine()
    model = model.cpu().eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    )
    return quantized


def build_float_from_fp32_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[INT8SentimentTransformer, dict[str, Any]]:
    """Restore FP32 weights and map them to the explicit architecture."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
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
            raise ValueError(
                f"FP32 checkpoint {name}={config[name]} does not match INT8 model {value}."
            )

    model = INT8SentimentTransformer(dropout=float(config.get("dropout", 0.1)))
    model.load_from_fp32_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def export_int8(model: INT8SentimentTransformer) -> INT8SentimentTransformer:
    """Pack token rows and convert linear layers for CPU inference."""
    exported = quantize_dynamic_int8(model)
    exported.token_embedding = PackedInt8Embedding.from_weight(model.token_embedding.weight)
    return exported.eval()


def build_int8_from_fp32_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[INT8SentimentTransformer, dict[str, Any]]:
    """Convert the original FP32 weights without fine-tuning."""
    model, checkpoint = build_float_from_fp32_checkpoint(checkpoint_path)
    return export_int8(model), checkpoint


def load_int8_checkpoint(checkpoint_path: str | Path) -> tuple[INT8SentimentTransformer, dict[str, Any]]:
    """Recreate the quantized architecture and restore an exported INT8 state."""
    configure_quantized_engine()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    model = INT8SentimentTransformer(dropout=float(config.get("dropout", 0.1)))
    model = quantize_dynamic_int8(model)
    state = checkpoint["model_state_dict"]
    if "token_embedding.packed_weight" in state:
        model.token_embedding = PackedInt8Embedding(VOCAB_SIZE, EMBED_DIM)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, checkpoint
