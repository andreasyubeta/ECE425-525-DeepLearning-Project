from datasets import DatasetDict, load_dataset


def load_sst2(val_fraction=0.1, seed=42):
    """Returns sst2 as train/validation/test, all with real labels"""

    raw = load_dataset("nyu-mll/glue", "sst2")

    # Holds out part of the training set for validation
    split = raw["train"].train_test_split(test_size = val_fraction, seed = seed)
    return DatasetDict({
        "train": split["train"],
        "validation": split["test"],
        "test": raw["validation"]
    })


if __name__ == "__main__":
    dataset = load_sst2()

    print(dataset)
    print(dataset["train"][0])
    