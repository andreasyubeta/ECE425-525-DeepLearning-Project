"""A small FP32 transformer for binary sentiment classification.

Run ``python3 FP-32/model.py`` from the repository root for a self-contained
training-step demonstration. Importing this file does not download data or train.
"""

from collections import Counter
from collections.abc import Iterable
import re

import torch
from torch import nn


VOCAB_SIZE = 6000  # Includes two reserved IDs: padding and unknown tokens.
MAX_LENGTH = 32
EMBED_DIM = 64
NUM_HEADS = 2  # Each attention head uses 64 / 2 = 32 features.
FF_DIM = 128
PAD_ID = 0
UNK_ID = 1


class Vocabulary:
    """Map the most frequent training tokens to integer IDs.

    This is preprocessing, so it is a regular Python class, not an nn.Module.
    The model has 6000 embedding rows even if a small corpus uses fewer IDs.
    """

    def __init__(self, training_texts: Iterable[str]) -> None:
        # Fit ONLY on training data; validation/test text must not influence
        # which words we select. Counter counts occurrences across the corpus.
        counts: Counter[str] = Counter()
        for text in training_texts:
            counts.update(self.tokenize(text))

        self.token_to_id = {"<pad>": PAD_ID, "<unk>": UNK_ID}
        # Reserve two slots, leaving room for 5998 ordinary tokens.
        for token, _ in counts.most_common(VOCAB_SIZE - 2):
            self.token_to_id[token] = len(self.token_to_id)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        # A simple lowercase word/punctuation tokenizer; contractions such as
        # "isn't" stay together. Reuse this exact tokenizer at inference time.
        return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text.lower())

    def encode(self, text: str) -> list[int]:
        # Unknown words use ID 1. Empty input also gets one unknown token so
        # attention never receives a sentence made entirely of padding.
        tokens = self.tokenize(text)[:MAX_LENGTH]
        ids = [self.token_to_id.get(token, UNK_ID) for token in tokens]
        ids = ids or [UNK_ID]
        return ids + [PAD_ID] * (MAX_LENGTH - len(ids))

    def batch_encode(self, texts: Iterable[str]) -> torch.Tensor:
        # Embedding lookups need INTEGER indices, even in an FP32 model.
        rows = [self.encode(text) for text in texts]
        if not rows:
            raise ValueError("Provide at least one text to batch_encode().")
        return torch.tensor(rows, dtype=torch.long)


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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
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
            x = self.encoder(x, src_key_padding_mask=padding_mask)

            # Pool token features into one sentence vector. Attention masks
            # exclude padded KEYS, but padded query positions can still produce
            # outputs. Exclude those outputs from the average explicitly.
            valid_tokens = (~padding_mask).unsqueeze(-1).to(dtype=torch.float32)
            sentence_features = (x * valid_tokens).sum(dim=1) / valid_tokens.sum(dim=1)

            # Return logits, without softmax. nn.CrossEntropyLoss expects these
            # raw scores and handles log-softmax internally during training.
            return self.classifier(sentence_features)  # Shape: [batch, 2].


def demo() -> None:
    """Show preprocessing, one training step, inference, and checkpoint saving."""
    torch.manual_seed(42)  # Make this demonstration repeatable on the same backend.

    # These four examples demonstrate the API; they cannot train a useful model.
    # For actual training, build Vocabulary from SST-2's training sentences.
    texts = [
        "A wonderful movie with excellent acting.",
        "I loved this charming and funny film.",
        "A boring movie with terrible acting.",
        "I hated this dull and disappointing film.",
    ]
    vocabulary = Vocabulary(texts)
    input_ids = vocabulary.batch_encode(texts)  # [4, 32], integer IDs.
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)  # [4], class indices.

    # CPU is sufficient for this small example. To use an accelerator, move
    # model, input_ids, AND labels to the same device with .to(device).
    model = FP32SentimentTransformer()
    loss_function = nn.CrossEntropyLoss()
    # model.parameters() recursively collects all registered trainable weights.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()  # Enable training behavior, including dropout.
    optimizer.zero_grad()  # Clear gradients left over from an earlier step.
    logits = model(input_ids)  # Calling the model executes forward().
    loss = loss_function(logits, labels)  # Compare raw scores with class IDs.
    loss.backward()  # Autograd computes gradients for every participating weight.
    optimizer.step()  # AdamW updates those weights using their gradients.

    model.eval()  # Disable dropout; this does not disable gradient tracking.
    with torch.no_grad():  # Separately disable gradient tracking for inference.
        probabilities = model(input_ids).softmax(dim=-1)
        predicted_classes = probabilities.argmax(dim=-1)

    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Logits shape: {tuple(logits.shape)}; dtype: {logits.dtype}")
    print(f"Loss after forward pass: {loss.item():.4f}")
    print("Class probabilities [negative, positive]:\n", probabilities)
    print("Predicted class IDs:", predicted_classes.tolist())
    print("Demo only: one training step does not yield reliable sentiment predictions.")

    # A state_dict is a mapping of names to tensors, not a serialized Python
    # model object. Always save the vocabulary with the weights: token IDs must
    # retain exactly the same meaning when you later reload the model.
    # Uncomment to save after training:
    # torch.save({"model_state_dict": model.state_dict(),
    #             "token_to_id": vocabulary.token_to_id}, "fp32_sentiment.pt")


if __name__ == "__main__":
    # This guard runs the demo only when executing this file as a script.
    demo()
