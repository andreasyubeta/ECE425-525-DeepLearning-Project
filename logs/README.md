# Training efficiency logs

Training and conversion automatically write metrics relative to the repository:

| Model | File | Operation |
| --- | --- | --- |
| FP32 | `logs/fp32_efficiency.jsonl` | Training, including each epoch and validation |
| FP32 fine-tuning | `logs/fp32_finetuning_efficiency.jsonl` | Training from an existing FP32 checkpoint and per-epoch validation |
| INT8 | `logs/int8_efficiency.jsonl` | FP32 conversion, embedding-aware fine-tuning, validation/test evaluation, and export |
| SNN | `logs/snn_efficiency.jsonl` | Training, including per-stage firing rates and sparsity |
| BNN | `streamlit_app/checkpoints/bnn_metrics.json` | Fine-tuning settings and duration, evaluation, and binary weight/embedding storage |

Each run using the shared logger **replaces its previous log**, including when a run
fails during data preparation. It does not append past runs. Invalid command
arguments are rejected before starting a run. Other models' files are preserved.
Generated JSONL files are ignored by Git; this README is tracked.

```bash
python3 FP-32/Train.py
python3 INT8/Train.py
python3 -m SNN.Train

# Optional: choose a different file, also replaced on every run.
python3 FP-32/Train.py --log-file logs/fp32_experiment.jsonl

# Watch measurements as the run progresses.
tail -f logs/fp32_efficiency.jsonl
```

## Recorded metrics

Every line is a JSON object with a UTC timestamp, model, operation, and event:

- `run_started`: device, Python/PyTorch versions, platform, and run settings.
- `model`: logical parameter count and parameter storage bytes, including packed
  INT8 linear weights, token weights, and token row scales. Optimizer state and
  serialization overhead are outside the count. Checkpoint/state sizes are
  measured separately.
- `phase`: elapsed wall time, process CPU time, and process peak resident memory.
  Training/evaluation phases also include examples/second, batches/second, average
  milliseconds/batch, loss, and accuracy. FP32 training includes non-padding input
  tokens/second. Data preparation and model setup are timed separately.
- `epoch` (FP32): training and validation loss/accuracy, separate training/validation
  times, epoch elapsed time including checkpoint export when selected, and training throughput.
- `epoch` (INT8): training loss with 8-bit token rows and validation loss/accuracy
  using the packed CPU export at the end of the epoch.
- `epoch` (SNN): classification loss, accuracy, firing rates, and spike counts for
  training and validation. Overall firing and spike counts count the final block output once.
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

INT8 records conversion and fine-tuning separately. The fine-tuning phase includes
the pre-training validation evaluation and the per-epoch export and evaluation.
Use `--epochs 0` for conversion with validation and test, or `--skip-evaluation`
for conversion alone. The latter leaves loss and accuracy values `null`.

Run the shared logger checks with `python3 -m unittest test_training_metrics -v`.
