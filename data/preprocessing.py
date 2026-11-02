"""Shared SST-2 splits, tokenization, and a persistent training vocabulary.

Run ``python3 -m data.preprocessing`` from the project root to prepare the data
and save ``data/vocabulary.json``. Importing this module does not load data.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets import DatasetDict
    import torch


VOCAB_SIZE = 6000
MAX_LENGTH = 32
PAD_ID = 0
UNK_ID = 1
DEFAULT_VOCABULARY_PATH = Path(__file__).resolve().parent / "vocabulary.json"


def load_sst2(val_fraction: float = 0.1, seed: int = 42) -> DatasetDict:
    """Load SST-2 and return reproducible train/validation/labeled-test splits."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1, exclusive.")

    # Only training needs datasets; JSON vocabulary loading works without it.
    from datasets import DatasetDict, load_dataset

    raw = load_dataset("nyu-mll/glue", "sst2")
    split = raw["train"].train_test_split(test_size=val_fraction, seed=seed)
    # The official GLUE test labels are hidden. Use its labeled validation set
    # as our final test set, separate from the validation holdout above.
    return DatasetDict({
        "train": split["train"],
        "validation": split["test"],
        "test": raw["validation"],
    })


class Vocabulary:
    """Map training tokens to IDs, using identical preprocessing in all models."""

    def __init__(self, training_texts: Iterable[str]) -> None:
        counts: Counter[str] = Counter()
        for text in training_texts:
            counts.update(self.tokenize(text))

        self.token_to_id = {"<pad>": PAD_ID, "<unk>": UNK_ID}
        for token, _ in counts.most_common(VOCAB_SIZE - 2):
            self.token_to_id[token] = len(self.token_to_id)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase and split words/punctuation, preserving contractions."""
        return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text.lower())

    def encode(self, text: str) -> list[int]:
        tokens = self.tokenize(text)[:MAX_LENGTH]
        ids = [self.token_to_id.get(token, UNK_ID) for token in tokens]
        # Avoid an all-padding input, including when the entered text is empty.
        ids = ids or [UNK_ID]
        return ids + [PAD_ID] * (MAX_LENGTH - len(ids))

    def batch_encode(self, texts: Iterable[str]) -> torch.Tensor:
        # Token IDs stay integers for FP32, INT8, SNN, and BNN alike.
        import torch

        rows = [self.encode(text) for text in texts]
        if not rows:
            raise ValueError("Provide at least one text to batch_encode().")
        return torch.tensor(rows, dtype=torch.long)

    def save(self, path: str | Path = DEFAULT_VOCABULARY_PATH) -> None:
        """Save the token-to-ID mapping as UTF-8 JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.token_to_id, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_VOCABULARY_PATH) -> Vocabulary:
        """Restore IDs without downloading data or rebuilding the vocabulary."""
        mapping = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(mapping, dict)
            or mapping.get("<pad>") != PAD_ID
            or mapping.get("<unk>") != UNK_ID
            or len(mapping) > VOCAB_SIZE
            or any(type(value) is not int for value in mapping.values())
            or set(mapping.values()) != set(range(len(mapping)))
        ):
            raise ValueError("Invalid vocabulary: expected consecutive IDs with <pad>=0 and <unk>=1.")

        vocabulary = cls([])
        vocabulary.token_to_id = mapping
        return vocabulary


def vocabulary_fingerprint(path: str | Path = DEFAULT_VOCABULARY_PATH) -> str:
    """Hash token IDs independently of JSON formatting and platform newlines."""
    vocabulary = Vocabulary.load(path)
    canonical = json.dumps(
        vocabulary.token_to_id, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_checkpoint_vocabulary(
    checkpoint: dict, path: str | Path = DEFAULT_VOCABULARY_PATH
) -> Vocabulary:
    """Verify the mapping, accepting legacy byte hashes with LF/CRLF newlines."""
    path = Path(path)
    vocabulary = Vocabulary.load(path)
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    compatible = {vocabulary_fingerprint(path)}
    compatible.update(
        hashlib.sha256(value).hexdigest()
        for value in (raw, lf, lf.replace(b"\n", b"\r\n"))
    )
    if checkpoint.get("vocabulary_sha256") not in compatible:
        raise ValueError(
            "Checkpoint vocabulary does not match data/vocabulary.json. "
            "Restore the vocabulary used to train this checkpoint."
        )
    return vocabulary


def prepare_data(
    val_fraction: float = 0.1,
    seed: int = 42,
    vocabulary_path: str | Path = DEFAULT_VOCABULARY_PATH,
) -> tuple[DatasetDict, Vocabulary]:
    """Load/split SST-2 and create or reuse the shared training-only vocabulary.

    Check an existing vocabulary against the current training split instead of
    silently overwriting IDs that already-trained models may depend on. If the
    data or split changes, use a different vocabulary_path for the new experiment.
    """
    dataset = load_sst2(val_fraction=val_fraction, seed=seed)
    training_vocabulary = Vocabulary(dataset["train"]["sentence"])
    vocabulary_path = Path(vocabulary_path)

    if vocabulary_path.exists():
        vocabulary = Vocabulary.load(vocabulary_path)
        if vocabulary.token_to_id != training_vocabulary.token_to_id:
            raise ValueError(
                "Saved vocabulary differs from this training split. "
                "Reuse the original data/split settings or choose a new vocabulary_path."
            )
    else:
        vocabulary = training_vocabulary
        vocabulary.save(vocabulary_path)

    return dataset, vocabulary


if __name__ == "__main__":
    dataset, vocabulary = prepare_data()
    print(dataset)
    print(f"Vocabulary: {len(vocabulary.token_to_id)} tokens")
    print(f"Shared JSON vocabulary: {DEFAULT_VOCABULARY_PATH}")
