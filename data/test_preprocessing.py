"""Offline preprocessing checks using small in-memory SST-2-shaped datasets."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from datasets import Dataset, DatasetDict

from data.preprocessing import MAX_LENGTH, Vocabulary, load_sst2, prepare_data


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.raw = DatasetDict({
            "train": Dataset.from_dict({
                "sentence": [f"sample{i}" for i in range(20)],
                "label": [i % 2 for i in range(20)],
            }),
            "validation": Dataset.from_dict({
                "sentence": ["holdoutonly"], "label": [1],
            }),
        })

    def test_reproducible_disjoint_splits_and_labeled_test(self):
        with patch("datasets.load_dataset", return_value=self.raw) as loader:
            first = load_sst2(val_fraction=0.2, seed=7)
            second = load_sst2(val_fraction=0.2, seed=7)
            different = load_sst2(val_fraction=0.2, seed=8)
        loader.assert_called_with("nyu-mll/glue", "sst2")
        self.assertEqual(first["train"].to_dict(), second["train"].to_dict())
        self.assertNotEqual(first["train"].to_dict(), different["train"].to_dict())
        self.assertEqual(len(first["train"]), 16)
        self.assertEqual(len(first["validation"]), 4)
        train = set(first["train"]["sentence"])
        validation = set(first["validation"]["sentence"])
        self.assertFalse(train & validation)
        self.assertEqual(train | validation, set(self.raw["train"]["sentence"]))
        self.assertEqual(first["test"].to_dict(), self.raw["validation"].to_dict())

    def test_prepare_saves_training_only_vocabulary_and_reuses_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "vocabulary.json"
            with patch("datasets.load_dataset", return_value=self.raw):
                dataset, vocabulary = prepare_data(vocabulary_path=path)
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8")),
                    vocabulary.token_to_id,
                )
                self.assertNotIn("holdoutonly", vocabulary.token_to_id)
                for sentence in dataset["validation"]["sentence"]:
                    self.assertNotIn(sentence, vocabulary.token_to_id)
                with patch.object(Vocabulary, "save") as save:
                    _, reused = prepare_data(vocabulary_path=path)
                    save.assert_not_called()
                self.assertEqual(reused.token_to_id, vocabulary.token_to_id)

    def test_json_round_trip_preserves_encoding_and_unicode(self):
        vocabulary = Vocabulary(["Café isn't bad!", "Good good movie."])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            vocabulary.save(path)
            restored = Vocabulary.load(path)
        self.assertEqual(restored.token_to_id, vocabulary.token_to_id)
        for text in ["CAFÉ isn't bad!", "unseen", "", "good " * 40]:
            self.assertEqual(restored.encode(text), vocabulary.encode(text))
            self.assertEqual(len(restored.encode(text)), MAX_LENGTH)
        self.assertEqual(restored.encode("unseen")[:2], [1, 0])
        self.assertEqual(restored.tokenize("Isn't good!"), ["isn't", "good", "!"])

    def test_changed_training_data_cannot_silently_replace_saved_ids(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            Vocabulary(["different training corpus"]).save(path)
            original = path.read_bytes()
            with patch("datasets.load_dataset", return_value=self.raw):
                with self.assertRaisesRegex(ValueError, "Saved vocabulary differs"):
                    prepare_data(vocabulary_path=path)
            self.assertEqual(path.read_bytes(), original)

    def test_rejects_invalid_saved_ids(self):
        invalid_mappings = [
            [],
            {"<pad>": 1, "<unk>": 0},
            {"<pad>": 0, "<unk>": 1, "word": 1},
            {"<pad>": 0, "<unk>": 1, "word": 6000},
            {"<pad>": False, "<unk>": 1},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            for mapping in invalid_mappings:
                with self.subTest(mapping=mapping):
                    path.write_text(json.dumps(mapping), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        Vocabulary.load(path)

    def test_invalid_fraction_rejected_before_loading(self):
        with patch("datasets.load_dataset") as loader:
            for fraction in (0, 1, -0.1, 1.1):
                with self.assertRaises(ValueError):
                    load_sst2(val_fraction=fraction)
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
