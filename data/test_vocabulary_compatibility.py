"""Checkpoint vocabulary checks without downloading SST-2."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data.preprocessing import Vocabulary, load_checkpoint_vocabulary, vocabulary_fingerprint


class VocabularyCompatibilityTests(unittest.TestCase):
    def test_fingerprint_preserves_ids_across_json_formats(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            Vocabulary(["café good movie"]).save(path)
            expected = vocabulary_fingerprint(path)
            mapping = json.loads(path.read_text())
            path.write_bytes(json.dumps(mapping, sort_keys=True, indent=4).replace("\n", "\r\n").encode())
            self.assertEqual(vocabulary_fingerprint(path), expected)
            self.assertEqual(load_checkpoint_vocabulary({"vocabulary_sha256": expected}, path).token_to_id, mapping)

    def test_legacy_windows_checkpoint_matches_unix_vocabulary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            Vocabulary(["good movie"]).save(path)
            digest = hashlib.sha256(path.read_bytes().replace(b"\n", b"\r\n")).hexdigest()
            load_checkpoint_vocabulary({"vocabulary_sha256": digest}, path)

    def test_changed_ids_or_missing_identity_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.json"
            Vocabulary(["good movie"]).save(path)
            digest = vocabulary_fingerprint(path)
            mapping = json.loads(path.read_text())
            mapping["good"], mapping["movie"] = mapping["movie"], mapping["good"]
            path.write_text(json.dumps(mapping))
            for checkpoint in ({"vocabulary_sha256": digest}, {}):
                with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
                    load_checkpoint_vocabulary(checkpoint, path)


if __name__ == "__main__":
    unittest.main()
