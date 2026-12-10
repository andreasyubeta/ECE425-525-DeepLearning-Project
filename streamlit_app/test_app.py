"""Verify the shared-input explorer against the committed checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).with_name("app.py")
CONVENTIONAL_MODELS = ("FP32", "INT8", "BNN")


def run_variants(app):
    next(button for button in app.button if button.label == "Run all variants").click().run()


class StreamlitAppTests(unittest.TestCase):
    def test_computation_cards_follow_actual_forward_passes(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

        def cards():
            return [element.proto.body for element in app.get("html") if 'class="explorer-run-card"' in element.proto.body]

        self.assertEqual(cards(), [])
        app.text_area(key="shared_text").set_value("that was a spectacular move")
        run_variants(app)

        first_cards = cards()
        models = (*CONVENTIONAL_MODELS, "SNN")
        self.assertEqual(len(first_cards), len(models))
        for name, card in zip(models, first_cards):
            result = app.session_state["inference_results"][name]
            self.assertIn(f"<h4>{name}</h4>", card)
            self.assertIn(f'data-pass-id="{result["forward_started_ns"]}"', card)
            self.assertIn(f'{result["latency_ms"]:.2f} ms</span>', card)
            self.assertIn(f'{result["evaluation"]["forward_bit_operations"]:,}</span>', card)

        app.radio(key="intermediate_view").set_value("Attention scores").run()
        self.assertEqual(cards(), first_cards)

        timesteps = next(slider for slider in app.slider if slider.label == "Timesteps")
        timesteps.set_value(1).run()
        snn_update = cards()
        self.assertEqual(snn_update[:3], first_cards[:3])
        self.assertNotEqual(snn_update[3], first_cards[3])

        run_variants(app)
        for previous, current in zip(snn_update, cards()):
            self.assertNotEqual(previous, current)
        self.assertFalse(app.exception)

    def test_quiz_progress_uses_the_latest_submission_for_each_model(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

        def progress():
            return [bar.proto.value for bar in app.get("progress")]

        self.assertEqual(progress(), [0, 0, 0, 0])

        app.radio(key="quiz_INT8_0").set_value("256")
        app.radio(key="quiz_INT8_1").set_value("Two different datasets")
        app.button(key="FormSubmitter:quiz_INT8-Check Answers").click().run()
        self.assertEqual(progress(), [0, 50, 0, 0])

        app.radio(key="quiz_BNN_0").set_value("-1 or +1")
        app.button(key="FormSubmitter:quiz_BNN-Check Answers").click().run()
        self.assertEqual(progress(), [0, 50, 100, 0])

        app.radio(key="quiz_INT8_1").set_value("The same trained model with different precisions").run()
        self.assertEqual(progress(), [0, 50, 100, 0])

        app.radio(key="quiz_INT8_1").set_value("The same trained model with different precisions")
        app.button(key="FormSubmitter:quiz_INT8-Check Answers").click().run()
        self.assertEqual(progress(), [0, 100, 100, 0])
        self.assertFalse(app.exception)

    def test_shared_sentence_shows_all_checkpoints_and_probability_tables(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        sentence = "A wonderful movie!"
        app.text_area(key="shared_text").set_value(sentence)
        run_variants(app)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        results = app.session_state["inference_results"]
        self.assertEqual(app.session_state["submitted_text"], sentence)
        self.assertEqual(set(results), {*CONVENTIONAL_MODELS, "SNN"})
        summary = next(frame.value for frame in app.dataframe if "Agrees with FP32" in frame.value)
        self.assertEqual(list(summary["Variant"]), [*CONVENTIONAL_MODELS, "SNN"])
        probability_tables = [frame.value for frame in app.dataframe if list(frame.value) == ["Class", "Probability"]]
        self.assertEqual(len(probability_tables), 4)
        for row, table in zip(summary.itertuples(index=False), probability_tables):
            result = results[row.Variant]
            self.assertEqual(row.Prediction, result["class_labels"][result["prediction"]].capitalize())
            self.assertEqual(row.Confidence, f"{result['confidence']:.1%}")
            self.assertEqual(list(table["Class"]), ["Negative", "Positive"])
            self.assertEqual(list(table["Probability"]), [f"{float(p):.1%}" for p in result["probabilities"]])

    def test_evaluation_table_compares_all_four_variants(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.text_area(key="shared_text").set_value("A wonderful movie!")
        run_variants(app)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        estimates = next(frame.value for frame in app.dataframe if "Forward bit ops (est.)" in frame.value)
        rows = estimates.set_index("Variant")
        self.assertEqual(list(rows.index), [*CONVENTIONAL_MODELS, "SNN"])
        self.assertEqual(
            list(rows["Validation source"]), ["Shared SST-2 holdout (6,735 examples)"] * 4,
        )
        self.assertEqual(list(rows["Tokens"]), [4] * 4)
        self.assertEqual(rows.loc["BNN", "Forward bit ops (est.)"], "10,559,488")
        self.assertTrue(any(
            "Binary weights in query, key, value, attention output, first feed-forward, second feed-forward, classifier"
            in caption.value for caption in app.caption
        ))
        for name, expected_bytes in {"FP32": 1_678_600, "INT8": 1_579_912, "BNN": 1_551_128, "SNN": 1_815_816}.items():
            metrics = app.session_state["inference_results"][name]["evaluation"]
            self.assertIsNotNone(metrics["validation_accuracy"])
            self.assertEqual(metrics["deployment_bytes"], expected_bytes)
            self.assertEqual(rows.loc[name, "Validation accuracy"], f"{metrics['validation_accuracy']:.2%}")
            self.assertEqual(rows.loc[name, "Parameter memory (est.)"], f"{expected_bytes / 1024**2:.2f} MiB")
            self.assertEqual(rows.loc[name, "Forward bit ops (est.)"], f"{metrics['forward_bit_operations']:,}")

    def test_all_heatmaps_heads_and_differences_reuse_submitted_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.multiselect(key="intermediate_models").set_value(list(CONVENTIONAL_MODELS))
        app.text_area(key="shared_text").set_value("good " * 40)
        run_variants(app)
        base_chart_count = len(app.get("vega_lite_chart"))
        with patch("streamlit_app.sections.intermediate.run_inference", side_effect=AssertionError("Unexpected rerun")):
            for view in ("Attention scores", "Q", "K", "V", "FFN"):
                app.radio(key="intermediate_view").set_value(view).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + len(CONVENTIONAL_MODELS))
                if view != "FFN":
                    head = app.radio(key="intermediate_head")
                    head.set_value(1 - head.value).run()
                    self.assertFalse(app.exception)
            app.toggle(key="intermediate_difference").set_value(True).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("vega_lite_chart")), base_chart_count + len(CONVENTIONAL_MODELS))
            self.assertEqual(
                sum("Difference from FP32" in item.value for item in app.caption), 2,
            )
            app.radio(key="intermediate_view").set_value("Prediction").run()
        self.assertFalse(app.exception)

    def test_preset_sets_the_shared_sentence(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.selectbox(key="preset").set_value("Clearly negative").run()
        text = app.text_area(key="shared_text").value
        self.assertEqual(text, "a boring mess with terrible dialogue")
        run_variants(app)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["submitted_text"], text)
        self.assertEqual(len(app.session_state["inference_results"]), 4)

    def test_blank_submission_preserves_the_last_run(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.multiselect(key="intermediate_models").set_value(["FP32"])
        app.text_area(key="shared_text").set_value("A good movie")
        run_variants(app)
        app.text_area(key="shared_text").set_value("   ")
        run_variants(app)
        self.assertFalse(app.exception)
        self.assertTrue(any("Type a sentence or pick an example first" in item.value for item in app.warning))
        self.assertEqual(app.session_state["submitted_text"], "A good movie")
        self.assertEqual(set(app.session_state["inference_results"]), {"FP32"})

    def test_missing_snn_checkpoint_shows_training_command(self):
        with TemporaryDirectory() as directory, patch("streamlit_app.inference.CHECKPOINT_DIRECTORY", Path(directory)):
            app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
            app.multiselect(key="intermediate_models").set_value(["SNN"])
            app.text_area(key="shared_text").set_value("A good movie")
            with patch("streamlit_app.snn_views.run_snn_inference") as inference:
                run_variants(app)
                inference.assert_not_called()
        self.assertFalse(app.exception)
        self.assertTrue(any("python -m SNN.Train" in item.value for item in app.info))
        self.assertEqual(app.session_state["inference_results"], {})

    def test_failed_checkpoint_does_not_block_other_model(self):
        from streamlit_app.inference import load_model

        def load_with_missing_fp32(name, *args, **kwargs):
            if name == "FP32":
                raise FileNotFoundError("FP32 checkpoint is missing")
            return load_model(name, *args, **kwargs)

        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.multiselect(key="intermediate_models").set_value(["FP32", "INT8"])
        app.text_area(key="shared_text").set_value("A good movie")
        with patch("streamlit_app.inference.load_model", side_effect=load_with_missing_fp32):
            run_variants(app)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)
        self.assertIn("checkpoint is missing", app.error[0].value)
        self.assertEqual(set(app.session_state["inference_results"]), {"INT8"})


if __name__ == "__main__":
    unittest.main()
