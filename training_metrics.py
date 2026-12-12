"""Shared, replace-on-run efficiency logs for model training and conversion."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import torch

from quantized_embeddings import PackedBinaryEmbedding, PackedInt8Embedding, token_embedding_storage_bytes

try:
    import resource
except ImportError:  # Windows does not provide process high-water RSS.
    resource = None

LOG_DIRECTORY = Path(__file__).resolve().parent / "logs"


def process_peak_rss_bytes():
    """Process-lifetime high-water RSS, converted to bytes on macOS/Linux."""
    if resource is None or sys.platform not in ("darwin", "linux"):
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def model_statistics(model):
    """Count logical parameters and the stored payload, including packed lookups."""
    tensors = list(model.parameters())
    packed_embeddings = [
        module for module in model.modules()
        if isinstance(module, (PackedBinaryEmbedding, PackedInt8Embedding))
    ]
    for module in model.modules():
        if isinstance(module, torch.ao.nn.quantized.dynamic.Linear):
            tensors.append(module.weight())
            if module.bias() is not None:
                tensors.append(module.bias())
    return {
        "parameter_count": sum(tensor.numel() for tensor in tensors) + sum(
            module.num_embeddings * module.embedding_dim for module in packed_embeddings
        ),
        "parameter_storage_bytes": sum(tensor.numel() * tensor.element_size() for tensor in tensors) + sum(
            token_embedding_storage_bytes(module) for module in packed_embeddings
        ),
    }


class EfficiencyLog:
    """One JSONL file per model, truncated at start and flushed after every event.

    Reuse this context around future SNN/BNN training entry points as well.
    RSS is explicitly a process-lifetime peak, not an isolated per-run measurement.
    """

    def __init__(self, model_name, operation, *, device="cpu", settings=None,
                 log_path=None, protected_paths=()):
        if model_name not in ("FP32", "INT8", "SNN", "BNN"):
            raise ValueError(f"Unknown model: {model_name}")
        self.model_name = model_name
        self.operation = operation
        self.device = torch.device(device)
        self.settings = settings or {}
        self.path = Path(log_path or LOG_DIRECTORY / f"{model_name.lower()}_efficiency.jsonl").resolve()
        if self.path in {Path(path).resolve() for path in protected_paths}:
            raise ValueError("Efficiency log must not replace a checkpoint, vocabulary, or metrics file.")
        self.summary = {}
        self._file = None

    def _synchronize(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()

    def record(self, event, **metrics):
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.model_name,
            "operation": self.operation,
            "event": event,
            **metrics,
        }
        self._file.write(json.dumps(row, allow_nan=False) + "\n")
        self._file.flush()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self.record(
            "run_started", device=str(self.device), settings=self.settings,
            python_version=platform.python_version(), torch_version=str(torch.__version__),
            platform=platform.platform(), process_peak_rss_bytes_at_start=process_peak_rss_bytes(),
        )
        print(f"Efficiency log: {self.path}", flush=True)
        try:
            self._synchronize()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    @contextmanager
    def phase(self, name, *, examples=None, batches=None, tokens=None, **fields):
        self._synchronize()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        metrics = dict(fields)
        completed = False
        try:
            yield metrics
            self._synchronize()
            completed = True
        finally:
            seconds = time.perf_counter() - wall_start
            metrics.update(
                wall_seconds=seconds, cpu_seconds=time.process_time() - cpu_start,
                status="completed" if completed else "failed",
                process_peak_rss_bytes=process_peak_rss_bytes(),
            )
            if completed:
                for label, count in (("examples", examples), ("batches", batches), ("tokens", tokens)):
                    if count is not None:
                        metrics[label] = count
                        metrics[f"{label}_per_second"] = count / seconds if seconds > 0 else None
                if batches:
                    metrics["milliseconds_per_batch"] = seconds * 1000 / batches
            self.record("phase", phase=name, **metrics)

    def __exit__(self, error_type, error, traceback):
        try:
            if error is None:
                self._synchronize()
            status = "completed" if error is None else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            metrics = {
                **self.summary,
                "status": status,
                "wall_seconds": time.perf_counter() - self._wall_start,
                "cpu_seconds": time.process_time() - self._cpu_start,
                "process_peak_rss_bytes": process_peak_rss_bytes(),
            }
            if self.device.type == "cuda" and torch.cuda.is_available():
                metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
                metrics["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
            if error is not None:
                metrics.update(error_type=error_type.__name__, error=str(error))
            self.record("run_finished", **metrics)
        finally:
            self._file.close()
        return False
