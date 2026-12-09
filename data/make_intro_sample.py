"""Save a small SST-2 overview for the app's Introduction section.

Run once from the repository root:  python -m data.make_intro_sample
The app reads the saved JSON, so it never needs to download SST-2 itself.
"""

from collections import Counter
import json
from pathlib import Path
import random

from data.preprocessing import load_sst2

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "streamlit_app" / "assets" / "sst2_overview.json"
TEST_OUTPUT_PATH = OUTPUT_PATH.parent / "sst2_test.json"
LABELS = ("negative", "positive")
EXAMPLES_PER_LABEL = 4


def main():
    dataset = load_sst2()

    split_sizes = {name: len(split) for name, split in dataset.items()}

    label_counts = {}
    for name, split in dataset.items():
        counts = Counter(list(split["label"]))
        label_counts[name] = [counts[0], counts[1]]

    word_counts = Counter(len(sentence.split()) for sentence in dataset["train"]["sentence"])

    rng = random.Random(0)
    examples = []
    for label_id, label_name in enumerate(LABELS):
        sentences = [row["sentence"].strip() for row in dataset["test"] if row["label"] == label_id]
        for sentence in rng.sample(sentences, EXAMPLES_PER_LABEL):
            examples.append({"Sentence": sentence, "Label": label_name})
    rng.shuffle(examples)

    overview = {
        "split_sizes": split_sizes,
        "label_counts": label_counts,
        "train_word_counts": {str(words): count for words, count in sorted(word_counts.items())},
        "examples": examples,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(overview, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}")

    test_rows = [{"sentence": row["sentence"].strip(), "label": int(row["label"])} for row in dataset["test"]]
    TEST_OUTPUT_PATH.write_text(json.dumps(test_rows, indent=1), encoding="utf-8")
    print(f"Saved {TEST_OUTPUT_PATH} ({len(test_rows)} sentences)")


if __name__ == "__main__":
    main()