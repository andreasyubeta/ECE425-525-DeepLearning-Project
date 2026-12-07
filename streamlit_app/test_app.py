"""Streamlit integration checks against the real FP32 and INT8 checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).with_name("app.py")


class StreamlitAppTests(unittest.TestCase):
    def test_predictions_show_checkpoint_labels_and_probabilities(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        for model in ("fp32", "int8"):
            app.text_area(key=f"{model}_text").set_value("A wonderful movie!")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.metric), 4)
        for index, model in enumerate(("FP32", "INT8")):
            result = app.session_state["inference_results"][model]
            self.assertEqual(app.metric[index * 2].value, result["class_labels"][result["prediction"]].capitalize())
            self.assertEqual(app.metric[index * 2 + 1].value, f"{result['confidence']:.1%}")
            table = app.dataframe[index].value
            self.assertEqual(list(table["Class"]), ["Negative", "Positive"])
            self.assertEqual(list(table["Probability"]), [f"{float(p):.1%}" for p in result["probabilities"]])

    def test_all_heatmaps_and_heads_reuse_submitted_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        for model in ("fp32", "int8"):
            app.text_area(key=f"{model}_text").set_value("good " * 40)
        app.button[0].click().run()
        confidences = [metric.value for metric in app.metric if metric.label == "Confidence"]
        with patch("streamlit_app.inference.run_inference", side_effect=AssertionError("Unexpected inference rerun")):
            for view in ("Attention scores", "Q", "K", "V", "FFN"):
                app.radio[0].set_value(view).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("vega_lite_chart")), 2)
                if view != "FFN":
                    app.radio[1].set_value(1).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("vega_lite_chart")), 2)
            app.radio[0].set_value("Prediction").run()
        self.assertEqual([metric.value for metric in app.metric if metric.label == "Confidence"], confidences)

    def test_blank_submission_clears_previous_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.text_area(key="fp32_text").set_value("A good movie")
        app.button[0].click().run()
        self.assertEqual(len(app.metric), 2)
        app.text_area(key="fp32_text").set_value("   ")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.warning), 1)
        self.assertFalse(app.metric)
        self.assertEqual(app.session_state["inference_results"], {})

    def test_unimplemented_models_show_availability_without_inference(self):
        with TemporaryDirectory() as directory, patch("streamlit_app.inference.CHECKPOINT_DIRECTORY", Path(directory)):
            app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
            app.text_area(key="snn_text").set_value("A good movie")
            app.text_area(key="bnn_text").set_value("A bad movie")
            with patch("streamlit_app.inference.run_inference") as inference:
                app.button[0].click().run()
                inference.assert_not_called()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.info), 2)
        self.assertFalse(app.metric)

    def test_failed_checkpoint_does_not_block_other_model(self):
        from streamlit_app.inference import load_model

        def load_with_missing_fp32(name):
            if name == "FP32":
                raise FileNotFoundError("FP32 checkpoint is missing")
            return load_model(name)

        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        for model in ("fp32", "int8"):
            app.text_area(key=f"{model}_text").set_value("A good movie")
        with patch("streamlit_app.inference.load_model", side_effect=load_with_missing_fp32):
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)
        self.assertIn("checkpoint is missing", app.error[0].value)
        self.assertEqual(len(app.metric), 2)
        self.assertEqual(set(app.session_state["inference_results"]), {"INT8"})


if __name__ == "__main__":
    unittest.main()
