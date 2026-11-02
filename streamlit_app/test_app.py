"""Streamlit integration checks against the real FP32 and INT8 checkpoints."""

from pathlib import Path
import unittest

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


if __name__ == "__main__":
    unittest.main()
