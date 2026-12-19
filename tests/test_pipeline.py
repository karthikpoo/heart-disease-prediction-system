"""Automated verification tests for data, ML pipelines, artifacts, and Streamlit UI."""

from __future__ import annotations

import json
import unittest

import joblib
import matplotlib.pyplot as plt
from streamlit.testing.v1 import AppTest

from src.config import (
    BEST_MODEL_PATH,
    DATASET_SUMMARY_PATH,
    EVALUATION_RESULTS_PATH,
    MODEL_SLUGS,
    MODELS_DIR,
    PROJECT_ROOT,
    SELECTED_FEATURES,
)
from src.data_loader import load_cleaned_dataset, load_raw_dataset
from src.evaluate_models import (
    plot_accuracy_comparison,
    plot_cp_disease_rate,
    plot_patient_vs_cohort,
    plot_prf_comparison,
    plot_single_confusion_matrix,
    plot_target_distribution,
)
from src.preprocessing import build_patient_dataframe, split_dataset, validate_patient_input


class TestHeartDiseasePipeline(unittest.TestCase):
    """Verify dataset integrity, strict algorithm set, saved models, and real predictions."""

    def test_raw_and_cleaned_dataset(self) -> None:
        raw_df = load_raw_dataset()
        self.assertEqual(raw_df.shape, (303, 14))
        self.assertEqual(int(raw_df.duplicated().sum()), 0)

        cleaned_df = load_cleaned_dataset()
        self.assertEqual(list(cleaned_df.columns), SELECTED_FEATURES + ["target"])
        self.assertEqual(len(cleaned_df), 303)
        self.assertEqual(int(cleaned_df.isna().sum().sum()), 0)
        self.assertEqual(int((cleaned_df["target"] == 0).sum()), 164)
        self.assertEqual(int((cleaned_df["target"] == 1).sum()), 139)

    def test_only_five_prescribed_models_and_artifacts(self) -> None:
        self.assertTrue(EVALUATION_RESULTS_PATH.exists())
        self.assertTrue(DATASET_SUMMARY_PATH.exists())
        self.assertTrue(BEST_MODEL_PATH.exists())

        evaluation = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
        model_names = [m["model_name"] for m in evaluation["models"]]
        self.assertEqual(set(model_names), set(MODEL_SLUGS.keys()))
        self.assertEqual(len(model_names), 5)

        for m in evaluation["models"]:
            for metric in ("accuracy", "precision", "recall", "f1_score"):
                self.assertGreater(m[metric], 0.0)
                self.assertLessEqual(m[metric], 1.0)
            cm = m["confusion_matrix"]
            self.assertEqual(sum(sum(row) for row in cm), evaluation["test_samples"])

        for slug in MODEL_SLUGS.values():
            self.assertTrue((MODELS_DIR / f"{slug}.joblib").exists())

    def test_all_five_models_predict_and_charts_render(self) -> None:
        evaluation = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
        cleaned_df = load_cleaned_dataset()
        _, X_test, _, _ = split_dataset(cleaned_df)

        for name, slug in MODEL_SLUGS.items():
            pipe = joblib.load(MODELS_DIR / f"{slug}.joblib")
            preds = pipe.predict(X_test)
            self.assertEqual(len(preds), len(X_test))
            self.assertTrue(set(preds).issubset({0, 1}))

        # Validate charts create cleanly without errors
        figs = [
            plot_accuracy_comparison(evaluation["models"], evaluation["best_model_name"]),
            plot_prf_comparison(evaluation["models"]),
            plot_single_confusion_matrix(evaluation["best_model_metrics"], is_best=True),
            plot_target_distribution(cleaned_df),
            plot_cp_disease_rate(cleaned_df),
            plot_patient_vs_cohort(
                {"age": 54, "trestbps": 122, "chol": 286, "thalach": 116}, cleaned_df
            ),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            plt.close(fig)

    def test_input_validation_and_best_model_prediction(self) -> None:
        ok, errs = validate_patient_input(54, 1, 4, 122, 286, 116)
        self.assertTrue(ok)
        self.assertEqual(errs, [])

        bad, bad_errs = validate_patient_input(10, 9, 5, 30, 900, 300)
        self.assertFalse(bad)
        self.assertEqual(len(bad_errs), 6)

        best_model = joblib.load(BEST_MODEL_PATH)
        neg_df = build_patient_dataframe(54, 0, 3, 110, 214, 158)
        pos_df = build_patient_dataframe(54, 1, 4, 122, 286, 116)

        self.assertEqual(int(best_model.predict(neg_df)[0]), 0)
        self.assertEqual(int(best_model.predict(pos_df)[0]), 1)

    def test_streamlit_app_all_pages_and_prediction_flow(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Home error: {at.exception}")

        # Navigate to Prediction page
        at.radio(key="nav_page").set_value("Heart Disease Prediction").run()
        self.assertEqual(len(at.exception), 0, f"Prediction load error: {at.exception}")

        # Click Load UCI Positive Example and submit form
        pos_btn = [b for b in at.button if "Positive Example" in b.label][0]
        pos_btn.click().run()
        self.assertEqual(len(at.exception), 0, f"Sample click error: {at.exception}")

        # Verify widgets updated when sample button was clicked
        age_widget = [w for w in at.number_input if "Age" in w.label][0]
        bp_widget = [w for w in at.number_input if "Blood Pressure" in w.label][0]
        self.assertEqual(int(age_widget.value), 54)
        self.assertEqual(int(bp_widget.value), 122)

        submit_btn = [b for b in at.button if "PREDICT HEART DISEASE" in b.label][0]
        submit_btn.click().run()
        self.assertEqual(len(at.exception), 0, f"Prediction submit error: {at.exception}")
        combined_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Heart Disease Likely Present", combined_md)

        # Navigate to Negative Example and verify Class 0 result
        neg_btn = [b for b in at.button if "Negative Example" in b.label][0]
        neg_btn.click().run()
        bp_widget_neg = [w for w in at.number_input if "Blood Pressure" in w.label][0]
        self.assertEqual(int(bp_widget_neg.value), 110)

        submit_btn = [b for b in at.button if "PREDICT HEART DISEASE" in b.label][0]
        submit_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        combined_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Heart Disease Not Detected", combined_md)

        # Navigate to Model Comparison
        at.radio(key="nav_page").set_value("Model Comparison").run()
        self.assertEqual(len(at.exception), 0, f"Comparison error: {at.exception}")
        comp_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Support Vector Machine (SVM)", comp_md)

        # Navigate to About the Project
        at.radio(key="nav_page").set_value("About the Project").run()
        self.assertEqual(len(at.exception), 0, f"About error: {at.exception}")


if __name__ == "__main__":
    unittest.main()
