# Shared preprocessing

`preprocessing.py` owns SST-2 loading, reproducible splitting, tokenization, and
the vocabulary used by FP32, INT8, SNN, and BNN. Importing it does not download
data, build a vocabulary, or write files.

From the project root, install dependencies and generate the shared JSON file:

```bash
python3 -m pip install -r FP-32/requirements.txt
python3 -m data.preprocessing
```

The first run downloads SST-2 through Hugging Face. With the default seed of 42,
90% of the original training data is used for training and 10% for validation.
The original labeled validation set serves as the test set.

Only the training split contributes to the vocabulary. Up to 5,998 frequent
tokens are assigned IDs, plus `<pad>` (0) and `<unk>` (1). Text is lowercased,
split into words/punctuation, and truncated or padded to 32 tokens. Unknown
words use ID 1. Empty input starts with ID 1 to avoid an all-padding sequence.

## Training

```python
from data.preprocessing import prepare_data

dataset, vocabulary = prepare_data()
input_ids = vocabulary.batch_encode(dataset["train"]["sentence"][:64])
```

`prepare_data()` writes `data/vocabulary.json` on the first run. The JSON is a
plain token-to-integer mapping. Later calls load it and check that it matches
the current training split; they do not silently replace an existing mapping.
If you intentionally change data or split settings, pass a new
`vocabulary_path` and retrain the corresponding models. The default output path
is relative to this module, independent of the terminal's working directory.

## Models and Streamlit inference

```python
from data.preprocessing import Vocabulary

vocabulary = Vocabulary.load()
token_ids = vocabulary.encode("A wonderful movie!")  # A list of 32 integer IDs.
```

`Vocabulary.load()` only reads the JSON file; it does not need Hugging Face
`datasets` or PyTorch. `batch_encode()` additionally requires PyTorch and returns
a `torch.long` tensor. Run from the project root or make the project root
available on Python's import path when importing this package from another app.

Keep the exact JSON vocabulary and preprocessing code with the model checkpoints
trained using them. Reassigning IDs changes which embedding row a token uses.
New checkpoints store a SHA-256 of the canonical token-to-ID mapping, independent
of JSON whitespace, ordering, or line endings. `load_checkpoint_vocabulary()`
verifies it before inference and also accepts older byte hashes with either LF
or CRLF line endings. FP32, INT8, BNN, and SNN share the committed token IDs.
INT8 and BNN learn separate token tables from the same FP32 initialization and
store their rows in compact formats.
`data/load_sst2.py` remains available for callers that only need dataset splits.

Run the offline checks with:

```bash
python3 -m unittest data.test_preprocessing -v
```
