"""Shared encoded SST-2 batches and portable training checkpoints."""

from pathlib import Path
import tempfile

import torch
from torch.utils.data import Dataset


class SST2Dataset(Dataset):
    """Encode each split once, then supply integer IDs and labels in batches."""

    def __init__(self, split, vocabulary):
        self.input_ids = vocabulary.batch_encode(split["sentence"])
        self.labels = torch.tensor(split["label"], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.input_ids[index], self.labels[index]


def save_checkpoint(path, model, **metadata):
    """Save portable CPU weights, replacing the previous checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        },
        **metadata,
    }
    # A partial write must not destroy the previous best epoch's checkpoint.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
