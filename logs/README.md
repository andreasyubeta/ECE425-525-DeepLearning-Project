# Training efficiency logs

Training and conversion automatically write metrics relative to the repository:

| Model | File | Operation |
| --- | --- | --- |
| FP32 | `logs/fp32_efficiency.jsonl` | Training, including each epoch and validation |
| INT8 | `logs/int8_efficiency.jsonl` | Conversion from FP32, optional validation/test evaluation, and export |
| SNN | `logs/snn_efficiency.jsonl` | Reserved for its future training loop |
| BNN | `logs/bnn_efficiency.jsonl` | Reserved for its future training loop |

Each actual run **replaces that model's previous file**, including when a run
fails during data preparation. It does not append past runs. Invalid command
arguments are rejected before starting a run. Other models' files are preserved.
Generated JSONL files are ignored by Git; this README is tracked.

```bash
python3 FP-32/Train.py
python3 INT8/Train.py

# Optional: choose a different file, also replaced on every run.
python3 FP-32/Train.py --log-file logs/fp32_experiment.jsonl

# Watch measurements as the run progresses.
tail -f logs/fp32_efficiency.jsonl
```

## Recorded metrics

Every line is a JSON object with a UTC timestamp, model, operation, and event:

- `run_started`: device, Python/PyTorch versions, platform, and run settings.
- `model`: logical parameter count and parameter storage bytes, including packed
  INT8 linear weights. Storage excludes buffers, optimizer state, and serialization
  metadata; checkpoint/state sizes are measured separately.
- `phase`: elapsed wall time, process CPU time, and process peak resident memory.
  Training/evaluation phases also include examples/second, batches/second, average
  milliseconds/batch, loss, and accuracy. FP32 training includes non-padding input
  tokens/second. Data preparation and model setup are timed separately.
- `epoch` (FP32): training and validation loss/accuracy, separate training/validation
  times, epoch elapsed time including checkpoint export when selected, and training throughput.
- `checkpoint_saved` (FP32): selected epoch, export time, path, and file size in bytes.
- `run_finished`: status (`completed`, `failed`, or `interrupted`), total wall/CPU
  time, process peak memory, and available run summaries. Failures include their
  exception type and message. Successful FP32 runs include total training time,
  aggregate throughput, best epoch/validation metrics, and checkpoint size. INT8
  includes conversion time, evaluation metrics, and FP32/INT8 serialized state sizes.

The file is flushed after every event, so completed phases and epochs are visible
while training. Exceptions still propagate normally. A forced process termination
may leave progress without a final summary.

Times are in seconds except `milliseconds_per_batch`; sizes are in bytes and
accuracy is a fraction from 0 to 1. Process CPU time may exceed wall time when
multiple CPU threads work concurrently. Process memory is the **lifetime high-water
RSS of that Python process**, with its starting value recorded; it is not an isolated
per-run peak. RSS is `null` on unsupported platforms. CUDA runs additionally reset
and report peak allocated/reserved device memory, and synchronize around timings
so asynchronous GPU work is included. CPU runs do not report GPU memory.

INT8 is post-training conversion, not optimization over training epochs. Its
conversion time and evaluation throughput describe those operations; they should
not be interpreted as directly comparable training speed against FP32 epochs.
Skipping evaluation leaves its loss/accuracy values `null` and creates no
evaluation timing records.

## Future SNN/BNN trainers

SNN and BNN currently have no training entry points, so no measurements are generated
for them yet. Wrap their eventual training loops using `training_metrics.EfficiencyLog`
with model name `SNN` or `BNN`. The same per-model filename and replacement policy apply:

```python
from training_metrics import EfficiencyLog

with EfficiencyLog("SNN", "training", device=device, settings={"epochs": epochs}) as run:
    for epoch in range(1, epochs + 1):
        with run.phase("training", epoch=epoch, examples=len(loader.dataset), batches=len(loader)) as metrics:
            loss, accuracy = train_one_epoch(model, loader)
            metrics.update(loss=loss, accuracy=accuracy)
```

Run the shared logger checks with `python3 -m unittest test_training_metrics -v`.
