"""Efficiency log lifecycle, timing, and quantized model accounting checks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from training_metrics import EfficiencyLog, model_statistics


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class EfficiencyLogTests(unittest.TestCase):
    def test_each_model_replaces_only_its_previous_log(self):
        with TemporaryDirectory() as directory, patch("training_metrics.LOG_DIRECTORY", Path(directory)):
            for name in ("FP32", "INT8", "SNN", "BNN"):
                with EfficiencyLog(name, "training") as run:
                    run.record("previous_run")
            untouched = (Path(directory) / "int8_efficiency.jsonl").read_bytes()
            with EfficiencyLog("FP32", "training") as run:
                run.record("new_run")
            events = read_events(Path(directory) / "fp32_efficiency.jsonl")
            self.assertEqual([row["event"] for row in events], ["run_started", "new_run", "run_finished"])
            self.assertEqual(events[-1]["status"], "completed")
            self.assertEqual((Path(directory) / "int8_efficiency.jsonl").read_bytes(), untouched)

    def test_phase_records_counts_and_throughput(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "efficiency.jsonl"
            with EfficiencyLog("FP32", "training", log_path=path) as run:
                with run.phase("training", examples=6, batches=2, tokens=18) as phase:
                    phase["loss"] = 0.5
                # Progress is visible before the run finishes.
                progress = read_events(path)
                self.assertEqual(progress[-1]["phase"], "training")
            row = read_events(path)[1]
            self.assertGreater(row["wall_seconds"], 0)
            self.assertGreaterEqual(row["cpu_seconds"], 0)
            self.assertEqual((row["examples"], row["batches"], row["tokens"]), (6, 2, 18))
            self.assertAlmostEqual(row["examples_per_second"] * row["wall_seconds"], 6)
            self.assertEqual(row["loss"], 0.5)

    def test_failures_and_interruptions_are_flushed_and_propagated(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "efficiency.jsonl"
            for error, expected_status in ((RuntimeError("bad data"), "failed"), (KeyboardInterrupt(), "interrupted")):
                with self.assertRaises(type(error)):
                    with EfficiencyLog("FP32", "training", log_path=path) as run:
                        with run.phase("training", examples=100):
                            raise error
                events = read_events(path)
                self.assertEqual(events[-1]["status"], expected_status)
                self.assertEqual(events[-1]["error_type"], type(error).__name__)
                self.assertNotIn("examples_per_second", events[1])

    def test_log_cannot_truncate_protected_artifacts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            path.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(ValueError, "must not replace"):
                EfficiencyLog("FP32", "training", log_path=path, protected_paths=(path,))
            self.assertEqual(path.read_bytes(), b"checkpoint")

    def test_cuda_timing_synchronizes_and_records_peak_memory(self):
        with (
            TemporaryDirectory() as directory,
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.synchronize") as synchronize,
            patch("torch.cuda.reset_peak_memory_stats") as reset,
            patch("torch.cuda.max_memory_allocated", return_value=4096),
            patch("torch.cuda.max_memory_reserved", return_value=8192),
        ):
            path = Path(directory) / "efficiency.jsonl"
            with EfficiencyLog("FP32", "training", device="cuda:0", log_path=path) as run:
                with run.phase("training"):
                    pass
            self.assertGreaterEqual(synchronize.call_count, 4)
            reset.assert_called_once()
            final = read_events(path)[-1]
            self.assertEqual(final["cuda_peak_allocated_bytes"], 4096)
            self.assertEqual(final["cuda_peak_reserved_bytes"], 8192)

    def test_packed_int8_weights_are_included_in_parameter_statistics(self):
        previous_engine = torch.backends.quantized.engine
        engines = [engine for engine in torch.backends.quantized.supported_engines if engine != "none"]
        if not engines:
            self.skipTest("No INT8 backend available")
        try:
            torch.backends.quantized.engine = engines[0]
            floating = nn.Sequential(nn.Linear(4, 2)).eval()
            quantized = torch.ao.quantization.quantize_dynamic(floating, {nn.Linear}, dtype=torch.qint8)
            self.assertEqual(model_statistics(floating)["parameter_count"], 10)
            self.assertEqual(model_statistics(quantized)["parameter_count"], 10)
            self.assertLess(model_statistics(quantized)["parameter_storage_bytes"],
                            model_statistics(floating)["parameter_storage_bytes"])
        finally:
            if previous_engine in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = previous_engine


if __name__ == "__main__":
    unittest.main()
