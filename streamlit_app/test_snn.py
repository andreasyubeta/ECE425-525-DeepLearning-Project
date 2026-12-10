"""SNN checkpoint integration and cross-session settings isolation."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from streamlit.testing.v1 import AppTest

from data.preprocessing import Vocabulary, vocabulary_fingerprint
from SNN.checkpoint import CHECKPOINT_FORMAT, CLASS_LABELS
from SNN.model import ModelConfig, SNNSentimentTransformer
from streamlit_app.inference import load_model, run_inference
from training_data import save_checkpoint

APP_PATH = Path(__file__).with_name("app.py")


class StreamlitSNNTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "snn-test.pt"
        vocabulary = Vocabulary.load()
        config = ModelConfig(embed_dim=16, ff_dim=32, max_length=12)
        torch.manual_seed(42)
        model = SNNSentimentTransformer(config)
        ids = vocabulary.batch_encode(["good movie", "bad movie"])[:, :config.max_length]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        torch.nn.functional.cross_entropy(model(ids), torch.tensor([1, 0])).backward()
        optimizer.step()
        save_checkpoint(
            self.path, model, format=CHECKPOINT_FORMAT, class_labels=list(CLASS_LABELS),
            epoch=1, model_config=asdict(config), vocabulary_sha256=vocabulary_fingerprint(),
        )

    def test_checkpoint_parameters_and_cached_settings_are_isolated(self):
        loaded = load_model("SNN", self.path)
        weights = {name: value.clone() for name, value in loaded.model.state_dict().items()}
        text = "good good"
        trained = run_inference("SNN", text, checkpoint_path=self.path)
        perturbed = run_inference(
            "SNN", text, checkpoint_path=self.path,
            settings=replace(trained["settings"], timesteps=2, threshold=0.55, beta=0.5),
        )
        restored = run_inference("SNN", text, checkpoint_path=self.path)
        self.assertEqual(perturbed["attention"]["Layer 1"].shape, (2, 4, 2, 2))
        self.assertEqual(trained["token_labels"], ["1: good", "2: good"])
        torch.testing.assert_close(trained["logits"], restored["logits"], rtol=0, atol=0)
        self.assertFalse(torch.equal(trained["logits"], perturbed["logits"]))
        self.assertEqual(loaded.model.neuron_settings, trained["settings"])
        for name, value in loaded.model.state_dict().items():
            torch.testing.assert_close(weights[name], value, atol=0, rtol=0)
        self.assertEqual(run_inference("SNN", "", checkpoint_path=self.path)["token_labels"], ["1: <unk>"])
        self.assertTrue(run_inference("SNN", "good " * 20, checkpoint_path=self.path)["truncated"])

    def test_controls_rerun_inference_but_view_changes_reuse_telemetry(self):
        with patch("streamlit_app.inference.CHECKPOINT_DIRECTORY", self.path.parent):
            app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
            app.multiselect(key="intermediate_models").set_value(["SNN"])
            base_chart_count = len(app.get("vega_lite_chart"))
            app.text_area(key="shared_text").set_value("A wonderful movie!")
            next(button for button in app.button if button.label == "Run all variants").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            initial = app.session_state["inference_results"]["SNN"]
            self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + 1)
            with patch("streamlit_app.snn_views.run_snn_inference", side_effect=AssertionError("Unexpected rerun")):
                for view in ("Membrane potential", "Attention co-activation", "Sparsity", "Temporal prediction", "Spike raster"):
                    app.radio(key="snn_view").set_value(view).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + 1)
            timesteps = next(slider for slider in app.slider if slider.label == "Timesteps")
            timesteps.set_value(1).run()
            self.assertFalse(app.exception)
            current = app.session_state["inference_results"]["SNN"]
            self.assertEqual(current["settings"].timesteps, 1)
            self.assertEqual(len(current["spikes_per_timestep"]), 1)
            summary = next(frame.value for frame in app.dataframe if "Confidence" in frame.value)
            self.assertEqual(list(summary["Variant"]), ["SNN"])
            self.assertEqual(summary["Confidence"].iloc[0], f"{current['confidence']:.1%}")
            before = initial["evaluation"]
            after = current["evaluation"]
            self.assertLess(after["forward_bit_operations"], before["forward_bit_operations"])
            self.assertEqual(after["deployment_bytes"], before["deployment_bytes"])
            self.assertEqual(after["validation_accuracy"], before["validation_accuracy"])
            estimates = next(frame.value for frame in app.dataframe if "SNN timesteps" in frame.value)
            self.assertEqual(estimates["SNN timesteps"].iloc[0], "1")
            self.assertEqual(estimates["Forward bit ops (est.)"].iloc[0], f"{after['forward_bit_operations']:,}")
            self.assertEqual(estimates["Validation accuracy"].iloc[0], "Unavailable")
            self.assertTrue(any("Experimental settings" in item.value for item in app.warning))
            second_session = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
            self.assertEqual(next(s.value for s in second_session.slider if s.label == "Timesteps"), 4)
            app.button(key="snn_reset").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(torch.equal(app.session_state["inference_results"]["SNN"]["logits"], initial["logits"]))
