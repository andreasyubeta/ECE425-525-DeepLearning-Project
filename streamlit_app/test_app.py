"""Streamlit integration checks against the real model checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).with_name("app.py")
NON_SPIKING_MODELS = ("FP32", "INT8", "BNN")


def submit(app):
    next(button for button in app.button if button.label == "Submit").click().run()


def prediction_metrics(app):
    return [metric for metric in app.metric if metric.label in ("Prediction", "SNN prediction", "Confidence")]


class StreamlitAppTests(unittest.TestCase):
    def test_predictions_show_checkpoint_labels_and_probabilities(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        model_order = [*NON_SPIKING_MODELS, "SNN"]
        app.multiselect(key="explorer_models").set_value(model_order).run()
        for model in model_order:
            app.text_area(key=f"{model.lower()}_text").set_value("A wonderful movie!")
        submit(app)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        results = app.session_state["inference_results"]
        self.assertEqual(set(results), {*NON_SPIKING_MODELS, "SNN"})
        predictions = [metric for metric in app.metric if metric.label == "Prediction"]
        confidences = [metric for metric in app.metric if metric.label == "Confidence"]
        tables = [frame.value for frame in app.dataframe if list(frame.value) == ["Class", "Probability"]]
        for index, model in enumerate(NON_SPIKING_MODELS):
            result = results[model]
            self.assertEqual(predictions[index].value, result["class_labels"][result["prediction"]].capitalize())
            self.assertEqual(confidences[index].value, f"{result['confidence']:.1%}")
            self.assertEqual(list(tables[index]["Class"]), ["Negative", "Positive"])
            self.assertEqual(list(tables[index]["Probability"]), [f"{float(p):.1%}" for p in result["probabilities"]])
        self.assertTrue(any(metric.label == "SNN prediction" for metric in app.metric))

    def test_all_heatmaps_and_heads_reuse_submitted_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        for model in NON_SPIKING_MODELS:
            app.text_area(key=f"{model.lower()}_text").set_value("good " * 40)
        submit(app)
        base_chart_count = len(app.get("vega_lite_chart"))
        confidences = [metric.value for metric in app.metric if metric.label == "Confidence"]
        with patch("streamlit_app.inference.run_inference", side_effect=AssertionError("Unexpected inference rerun")):
            for view in ("Attention scores", "Q", "K", "V", "FFN"):
                app.radio(key="explorer_view").set_value(view).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + len(NON_SPIKING_MODELS))
                if view != "FFN":
                    head = app.radio(key="explorer_head")
                    head.set_value(1 - head.value).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + len(NON_SPIKING_MODELS))
            app.radio(key="explorer_view").set_value("Prediction").run()
        self.assertEqual([metric.value for metric in app.metric if metric.label == "Confidence"], confidences)

    def test_blank_submission_clears_previous_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.text_area(key="fp32_text").set_value("A good movie")
        submit(app)
        self.assertEqual(len(prediction_metrics(app)), 2)
        app.text_area(key="fp32_text").set_value("   ")
        submit(app)
        self.assertFalse(app.exception)
        self.assertTrue(any(warning.value == "Enter text for at least one model." for warning in app.warning))
        self.assertFalse(prediction_metrics(app))
        self.assertEqual(app.session_state["inference_results"], {})

    def test_missing_snn_checkpoint_shows_training_command(self):
        with TemporaryDirectory() as directory, patch("streamlit_app.inference.CHECKPOINT_DIRECTORY", Path(directory)):
            app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
            app.text_area(key="snn_text").set_value("A good movie")
            with patch("streamlit_app.inference.run_inference") as inference:
                submit(app)
                inference.assert_not_called()
        self.assertFalse(app.exception)
        self.assertTrue(any("python -m SNN.Train" in item.value for item in app.info))
        self.assertFalse(prediction_metrics(app))

    def test_failed_checkpoint_does_not_block_other_model(self):
        from streamlit_app.inference import load_model

        def load_with_missing_fp32(name, *args, **kwargs):
            if name == "FP32":
                raise FileNotFoundError("FP32 checkpoint is missing")
            return load_model(name, *args, **kwargs)

        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        for model in ("fp32", "int8"):
            app.text_area(key=f"{model}_text").set_value("A good movie")
        with patch("streamlit_app.inference.load_model", side_effect=load_with_missing_fp32):
            submit(app)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)
        self.assertIn("checkpoint is missing", app.error[0].value)
        self.assertEqual(len(prediction_metrics(app)), 2)
        self.assertEqual(set(app.session_state["inference_results"]), {"INT8"})


if __name__ == "__main__":
    unittest.main()
