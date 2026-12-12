"""Verify the shared-input explorer against the committed checkpoints."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit_app.metrics import format_memory

APP_PATH = Path(__file__).with_name("app.py")
CONVENTIONAL_MODELS = ("FP32", "INT8", "BNN")


def run_variants(app):
    next(button for button in app.button if button.label == "Run all variants").click().run()


class StreamlitAppTests(unittest.TestCase):
    def test_recommender_displays_all_models_within_each_budget_in_rank_order(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

        def recommendation():
            return next(
                (element.proto.body for element in app.get("html")
                 if 'class="explorer-matching-models"' in element.proto.body),
                "",
            )

        self.assertEqual(re.findall(r"<h4>([^<]+)</h4>", recommendation()), ["BNN", "FP32", "INT8", "SNN"])
        app.multiselect(key="recommender_models").set_value(["FP32", "INT8"]).run()
        self.assertEqual(re.findall(r"<h4>([^<]+)</h4>", recommendation()), ["FP32", "INT8"])
        app.selectbox(key="recommender_method").set_value("Balanced").run()
        self.assertEqual(re.findall(r"<h4>([^<]+)</h4>", recommendation()), ["INT8", "FP32"])
        self.assertIn("<dt>Throughput (est.)</dt><dd>104.6 inferences/s</dd>", recommendation())
        app.selectbox(key="recommender_method").set_value("Highest validation accuracy").run()
        app.slider(key="recommender_throughput").set_value(50).run()
        self.assertEqual(re.findall(r"<h4>([^<]+)</h4>", recommendation()), ["INT8"])

        app.slider(key="recommender_memory").set_value(100).run()
        self.assertEqual(recommendation(), "")
        estimates = next(frame.value for frame in app.dataframe if "Budget fit" in frame.value)
        self.assertEqual(estimates.set_index("Candidate").loc["INT8", "Budget fit"], "Outside limits (memory)")

        app.multiselect(key="recommender_models").set_value(["BNN"]).run()
        self.assertIn("<h4>BNN</h4>", recommendation())
        app.slider(key="recommender_energy").set_value(208.0).run()
        self.assertIn("<dt>Compute energy per inference (est.)</dt><dd>205.5 µJ</dd>", recommendation())
        app.number_input(key="recommender_energy_per_op").set_value(2.0).run()
        self.assertEqual(recommendation(), "")
        self.assertTrue(any("No selected model meets all three limits" in item.value for item in app.warning))

        app.multiselect(key="recommender_models").set_value(["SNN"]).run()
        app.slider(key="recommender_memory").set_value(app.slider(key="recommender_memory").proto.max)
        app.slider(key="recommender_energy").set_value(app.slider(key="recommender_energy").proto.max)
        app.slider(key="recommender_throughput").set_value(0).run()
        self.assertIn("<h4>SNN</h4>", recommendation())
        self.assertIn("<dt>Trained timesteps</dt><dd>4</dd>", recommendation())

        app.multiselect(key="recommender_models").set_value([]).run()
        self.assertEqual(recommendation(), "")
        self.assertEqual(app.subheader[-1].value, "Choosing a model for deployment")
        self.assertFalse(app.exception)

    def test_recommender_rescales_sliders_from_selected_models_and_hardware(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        keys = ("recommender_memory", "recommender_energy", "recommender_throughput")

        def slider_maxima():
            return tuple(app.slider(key=key).proto.max for key in keys)

        self.assertEqual(slider_maxima(), (1800, 1300, 130))
        app.slider(key="recommender_memory").set_value(1200.0).run()
        app.multiselect(key="recommender_models").set_value(["BNN"]).run()
        self.assertEqual(slider_maxima(), (70, 210, 130))
        self.assertEqual(app.slider(key="recommender_memory").value, 70)

        app.multiselect(key="recommender_models").set_value(["FP32"]).run()
        self.assertEqual(slider_maxima(), (1700, 1300, 30))
        self.assertEqual(app.slider(key="recommender_memory").value, 1200)
        app.number_input(key="recommender_capacity").set_value(0.1).run()
        app.number_input(key="recommender_energy_per_op").set_value(0.001).run()
        for key, upper in zip(keys, (1700, 2, 0.09)):
            self.assertAlmostEqual(app.slider(key=key).proto.max, upper)
        self.assertEqual(app.slider(key="recommender_throughput").proto.step, 0.001)
        self.assertFalse(app.exception)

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

        app.radio(key="quiz_INT8_1").set_value("The trained FP32 checkpoint").run()
        self.assertEqual(progress(), [0, 50, 100, 0])

        app.radio(key="quiz_INT8_1").set_value("The trained FP32 checkpoint")
        app.button(key="FormSubmitter:quiz_INT8-Check Answers").click().run()
        self.assertEqual(progress(), [0, 100, 100, 0])
        self.assertFalse(app.exception)

    def test_snn_quiz_explains_subtractive_reset_after_a_fixed_reset_answer(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.radio(key="quiz_SNN_0").set_value("When its membrane potential reaches the threshold")
        reset_question = app.radio(key="quiz_SNN_1")
        self.assertEqual(reset_question.label, "When does a neuron in our model fire, and what happens to its voltage?")
        reset_question.set_value("It fires above the threshold and resets its voltage to zero.")
        app.button(key="FormSubmitter:quiz_SNN-Check Answers").click().run()
        feedback = next(item.value for item in app.error if reset_question.label in item.value)
        self.assertIn("Resetting to zero is common", feedback)
        self.assertIn("Our neuron immediately subtracts the threshold value", feedback)

        app.radio(key="quiz_SNN_1").set_value("It fires above the threshold and subtracts the threshold from its voltage.")
        app.button(key="FormSubmitter:quiz_SNN-Check Answers").click().run()
        self.assertTrue(any(reset_question.label in item.value for item in app.success))
        self.assertEqual(app.get("progress")[-1].proto.value, 100)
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
        model_cards = next(
            element.proto.body for element in app.get("html") if 'class="explorer-model-grid"' in element.proto.body
        )
        cards = model_cards.split("</article>")
        expected = (
            ("FP32", "82.41%", "FP32 (32-bit)", "1.60 MiB", "1,245,843,456"),
            ("INT8", "82.32%", "INT8 (8-bit)", "441.3 KiB", "239,087,616"),
            ("BNN", "84.59%", "Binary (1-bit)", "61.6 KiB", "205,529,088"),
        )
        for card, (name, accuracy, precision, memory, bit_operations) in zip(cards, expected):
            self.assertIn(f"<h4>{name}</h4>", card)
            self.assertIn(f"<dt>Validation accuracy</dt><dd>{accuracy}</dd>", card)
            self.assertIn(f"<dt>Weight precision</dt><dd>{precision}</dd>", card)
            self.assertIn(f"<dt>Total parameter memory (est.)</dt><dd>{memory}</dd>", card)
            self.assertIn("<dt>Parameter count</dt><dd>419,650</dd>", card)
            self.assertIn(
                f"<dt>Bit operations per forward pass (32 tokens, est.)</dt><dd>{bit_operations}</dd>", card,
            )
        self.assertIn("<dt>Trained timesteps</dt><dd>4</dd>", cards[3])
        self.assertNotIn("Bit operations per forward pass", cards[3])

        methodology = next(
            panel for panel in app.expander if panel.label == "How model card metrics are calculated"
        )
        explanations = methodology.markdown[0].value
        for metric in (
            "Validation accuracy", "Weight precision", "Total parameter memory (est.)",
            "Parameter count", "Bit operations per forward pass (est.)", "SNN spike encoding and trained timesteps",
        ):
            self.assertIn(f"**{metric}**", explanations)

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
        self.assertEqual(rows.loc["FP32", "Validation accuracy"], "82.41%")
        self.assertEqual(rows.loc["BNN", "Forward bit ops (est.)"], "10,559,488")
        self.assertTrue(any(
            "Binary weights in query, key, value, attention output, first feed-forward, second feed-forward, classifier"
            in caption.value for caption in app.caption
        ))
        self.assertEqual(rows.loc["INT8", "Token embedding memory"], "398.4 KiB")
        self.assertEqual(rows.loc["BNN", "Token embedding memory"], "46.9 KiB")
        for name, expected_bytes in {"FP32": 1_678_600, "INT8": 451_912, "BNN": 63_128, "SNN": 1_815_816}.items():
            metrics = app.session_state["inference_results"][name]["evaluation"]
            self.assertIsNotNone(metrics["validation_accuracy"])
            self.assertEqual(metrics["deployment_bytes"], expected_bytes)
            self.assertEqual(rows.loc[name, "Validation accuracy"], f"{metrics['validation_accuracy']:.2%}")
            self.assertEqual(rows.loc[name, "Parameter memory (est.)"], format_memory(expected_bytes))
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
