import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

# Allows us to import data/load_sst2.py from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from data.load_sst2 import load_sst2
from model import FP32SentimentTransformer, Vocabulary


# =========================
# SETTINGS
# =========================

BATCH_SIZE = 64
NUM_EPOCHS = 5
LEARNING_RATE = 3e-4


# =========================
# DATASET WRAPPER
# =========================

class SST2Dataset(Dataset):

    def __init__(self, split, vocabulary):
        self.split = split
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):

        sentence = self.split[index]["sentence"]
        label = self.split[index]["label"]

        # Convert sentence → list of 32 integer token IDs
        input_ids = self.vocabulary.encode(sentence)

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )


# =========================
# VALIDATION FUNCTION
# =========================

def evaluate(model, data_loader, loss_function, device):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():

        for input_ids, labels in data_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids)

            loss = loss_function(logits, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_examples += labels.size(0)

    average_loss = total_loss / total_examples

    accuracy = total_correct / total_examples

    return average_loss, accuracy


# =========================
# MAIN TRAINING CODE
# =========================

def main():

    torch.manual_seed(42)

    # ---------------------
    # 1. LOAD SST-2
    # ---------------------

    dataset = load_sst2()

    train_split = dataset["train"]
    validation_split = dataset["validation"]

    print("Training examples:", len(train_split))
    print("Validation examples:", len(validation_split))


    # ---------------------
    # 2. BUILD VOCABULARY
    # ---------------------

    print("\nBuilding vocabulary...")

    vocabulary = Vocabulary(
        train_split["sentence"]
    )

    print(
        "Vocabulary size:",
        len(vocabulary.token_to_id)
    )


    # ---------------------
    # 3. CREATE DATASETS
    # ---------------------

    train_dataset = SST2Dataset(
        train_split,
        vocabulary
    )

    validation_dataset = SST2Dataset(
        validation_split,
        vocabulary
    )


    # ---------------------
    # 4. CREATE MINI-BATCHES
    # ---------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    # ---------------------
    # 5. DEVICE
    # ---------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Using device:", device)


    # ---------------------
    # 6. MODEL
    # ---------------------

    model = FP32SentimentTransformer()

    model = model.to(device)


    # ---------------------
    # 7. LOSS + OPTIMIZER
    # ---------------------

    loss_function = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # ---------------------
    # 8. TRAIN
    # ---------------------

    for epoch in range(NUM_EPOCHS):

        model.train()

        total_loss = 0.0
        total_examples = 0

        for input_ids, labels in train_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            logits = model(input_ids)

            # Loss
            loss = loss_function(
                logits,
                labels
            )

            # Backpropagation
            loss.backward()

            # Update parameters
            optimizer.step()

            total_loss += (
                loss.item()
                * labels.size(0)
            )

            total_examples += labels.size(0)


        training_loss = (
            total_loss / total_examples
        )


        # -----------------
        # VALIDATION
        # -----------------

        validation_loss, accuracy = evaluate(
            model,
            validation_loader,
            loss_function,
            device
        )


        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
            f"Train Loss: {training_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Accuracy: {accuracy * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
