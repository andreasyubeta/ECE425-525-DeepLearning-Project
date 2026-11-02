# Purpose:
# Define the FP32 sentiment transformer architecture and forward pass.
# Dataset preparation, training, and checkpoint saving belong in train.py.

from pathlib import Path
import sys

import torch
from torch import nn


# Keep direct execution and existing ``from model import Vocabulary`` users working.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import MAX_LENGTH, PAD_ID, UNK_ID, VOCAB_SIZE, Vocabulary


EMBED_DIM = 64
NUM_HEADS = 2  # Each attention head uses 64 / 2 = 32 features.
FF_DIM = 128


class FP32SentimentTransformer(nn.Module):
    """One encoder layer followed by mean pooling and a two-class head.

    Input:  token IDs, shape [batch_size, sequence_length], torch.long.
    Output: raw class scores (logits), shape [batch_size, 2], torch.float32.
    Class 0 is negative; class 1 is positive (matching SST-2 labels).
    """

    def __init__(self, dropout: float = 0.1) -> None:
        # nn.Module is PyTorch's base class for layers AND complete models.
        # Its constructor must run before we assign child layers to self.
        super().__init__()

        # Assigning an nn.Module to self registers it as a child. PyTorch then
        # discovers its weights through model.parameters(), moves it with
        # model.to(device), and saves it through model.state_dict().
        # Specify float32 explicitly instead of relying on the global default.
        self.token_embedding = nn.Embedding(
            VOCAB_SIZE, EMBED_DIM, padding_idx=PAD_ID, dtype=torch.float32
        )
        # A second lookup table learns one positional vector per input slot.
        self.position_embedding = nn.Embedding(
            MAX_LENGTH, EMBED_DIM, dtype=torch.float32
        )
        self.embedding_dropout = nn.Dropout(dropout)

        # This built-in module already connects:
        #   1. nn.MultiheadAttention (including learned Q/K/V projections)
        #   2. residual addition, dropout, and nn.LayerNorm
        #   3. feedforward: Linear(64, 128) -> ReLU -> dropout -> Linear(128, 64)
        #   4. another residual addition, dropout, and nn.LayerNorm
        # We instantiate it ONCE, giving exactly one transformer encoder layer.
        # An nn.TransformerEncoder wrapper is useful for stacking layers but
        # is unnecessary here. There is no decoder or causal attention mask.
        self.encoder = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=FF_DIM,
            dropout=dropout,
            activation="relu",
            batch_first=True,  # Use [batch, tokens, features].
            norm_first=False,  # LayerNorm follows each residual addition.
            dtype=torch.float32,
        )

        # nn.Linear computes x @ weight.T + bias. Here it maps a sentence's
        # 64 features to two scores: negative sentiment and positive sentiment.
        self.classifier = nn.Linear(EMBED_DIM, 2, dtype=torch.float32)

    def _forward_impl(self, input_ids: torch.Tensor, collect: bool = False):
        # forward() describes how registered modules connect. Call model(ids)
        # rather than model.forward(ids): nn.Module.__call__ handles hooks too.
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long integer token IDs.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length].")
        batch_size, sequence_length = input_ids.shape
        if batch_size == 0 or not 1 <= sequence_length <= MAX_LENGTH:
            raise ValueError("Provide a nonempty batch with 1 to 32 tokens per input.")
        if ((input_ids < 0) | (input_ids >= VOCAB_SIZE)).any():
            raise ValueError("Token IDs must be between 0 and 5999 inclusive.")

        # True means 'ignore this token' for src_key_padding_mask. Its shape
        # is [batch, tokens]. Reject all-padding rows to avoid undefined attention.
        padding_mask = input_ids.eq(PAD_ID)
        if padding_mask.all(dim=1).any():
            raise ValueError("Each input must contain at least one non-padding token.")

        # Disable automatic mixed precision inside this model so floating-point
        # operations stay FP32 even if the caller uses an autocast context.
        # Keep the model in float32: do not call model.half() or model.bfloat16().
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            # Create positions on the same CPU/GPU as the input. The position
            # embedding [1, tokens, 64] broadcasts across the whole batch.
            positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
            x = self.token_embedding(input_ids) + self.position_embedding(positions)
            x = self.embedding_dropout(x)  # Shape: [batch, tokens, 64].
            if collect:
                # Request per-head weights from the trained attention module.
                # Use the encoder's own layers so checkpoint parameters and the
                # post-norm residual ordering remain identical to normal inference.
                q, k, v = nn.functional.linear(
                    x, self.encoder.self_attn.in_proj_weight, self.encoder.self_attn.in_proj_bias
                ).chunk(3, dim=-1)
                head_dim = EMBED_DIM // NUM_HEADS
                q, k, v = (
                    value.reshape(batch_size, sequence_length, NUM_HEADS, head_dim).transpose(1, 2)
                    for value in (q, k, v)
                )
                attention_output, attention_weights = self.encoder.self_attn(
                    x, x, x, key_padding_mask=padding_mask,
                    need_weights=True, average_attn_weights=False,
                )
                x = self.encoder.norm1(x + self.encoder.dropout1(attention_output))
                ffn_hidden = self.encoder.activation(self.encoder.linear1(x))
                ffn_output = self.encoder.linear2(self.encoder.dropout(ffn_hidden))
                x = self.encoder.norm2(x + self.encoder.dropout2(ffn_output))
            else:
                x = self.encoder(x, src_key_padding_mask=padding_mask)

            # Pool token features into one sentence vector. Attention masks
            # exclude padded KEYS, but padded query positions can still produce
            # outputs. Exclude those outputs from the average explicitly.
            valid_tokens = (~padding_mask).unsqueeze(-1).to(dtype=torch.float32)
            sentence_features = (x * valid_tokens).sum(dim=1) / valid_tokens.sum(dim=1)

            # Return logits, without softmax. nn.CrossEntropyLoss expects these
            # raw scores and handles log-softmax internally during training.
            logits = self.classifier(sentence_features)  # Shape: [batch, 2].
            if not collect:
                return logits
            probabilities = logits.softmax(dim=-1)
            confidence, prediction = probabilities.max(dim=-1)
            return {
                "logits": logits, "probabilities": probabilities,
                "prediction": prediction, "confidence": confidence,
                "attention_weights": attention_weights, "q": q, "k": k, "v": v,
                "ffn_hidden": ffn_hidden, "encoded_tokens": x,
                "sentence_features": sentence_features,
            }

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return raw logits for training and ordinary inference."""
        return self._forward_impl(input_ids)

    def forward_with_intermediates(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return logits and per-head/FFN tensors for the Streamlit visualizations."""
        return self._forward_impl(input_ids, collect=True)
