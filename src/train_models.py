"""Train, evaluate, compare, and persist the five prescribed ML algorithms."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    DATASET_SUMMARY_PATH,
    EVALUATION_RESULTS_PATH,
    MODEL_SLUGS,
    MODELS_DIR,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TEST_SIZE,
)
from src.data_loader import load_raw_dataset, prepare_dataset
from src.evaluate_models import evaluate_model, select_best_model
from src.preprocessing import build_preprocessor, split_dataset


def build_prescribed_models() -> dict[str, Pipeline]:
    """
    Build Scikit-learn pipelines for STRICTLY the five prescribed algorithms.

    Each pipeline fits its own preprocessor (imputer, scaler, one-hot encoder)
    strictly on X_train to guarantee zero data leakage.
    """
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Support Vector Machine (SVM)": SVC(
            kernel="rbf",
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=RANDOM_STATE,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def train_and_evaluate_all() -> dict[str, Any]:
    """Execute the full training, evaluation, comparison, and persistence workflow."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    cleaned_df, dataset_summary = prepare_dataset(raw_df, save_cleaned=True)

    X_train, X_test, y_train, y_test = split_dataset(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    pipelines = build_prescribed_models()
    model_results: list[dict[str, Any]] = []

    for model_name, pipeline in pipelines.items():
        # Fit preprocessing + model strictly on training split
        pipeline.fit(X_train, y_train)

        # Persist individual trained pipeline
        slug = MODEL_SLUGS[model_name]
        model_path = MODELS_DIR / f"{slug}.joblib"
        joblib.dump(pipeline, model_path)

        # Evaluate on the exact same held-out test split
        metrics = evaluate_model(
            model_name=model_name,
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        metrics["model_file"] = f"models/{slug}.joblib"
        model_results.append(metrics)

    best_result = select_best_model(model_results)
    best_name = best_result["model_name"]
    best_slug = MODEL_SLUGS[best_name]
    shutil.copy2(MODELS_DIR / f"{best_slug}.joblib", BEST_MODEL_PATH)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_class_distribution": {
            str(int(k)): int(v) for k, v in y_train.value_counts().sort_index().items()
        },
        "test_class_distribution": {
            str(int(k)): int(v) for k, v in y_test.value_counts().sort_index().items()
        },
        "features_used": SELECTED_FEATURES,
        "selection_criterion": (
            "Highest F1-Score on the held-out test set "
            "(tie-breakers: Accuracy, Recall, Precision)."
        ),
        "best_model_name": best_name,
        "best_model_file": "models/best_model.joblib",
        "best_model_metrics": best_result,
        "models": model_results,
    }

    EVALUATION_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    DATASET_SUMMARY_PATH.write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    results = train_and_evaluate_all()
    print("=== Heart Disease Prediction System: Training Complete ===")
    print(
        f"Train samples: {results['train_samples']} | "
        f"Test samples: {results['test_samples']} | "
        f"Random state: {results['random_state']}"
    )
    print("-" * 82)
    print(f"{'Algorithm':<32} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 82)
    for m in sorted(results["models"], key=lambda x: x["f1_score"], reverse=True):
        print(
            f"{m['model_name']:<32} "
            f"{m['accuracy']*100:>9.2f}% "
            f"{m['precision']*100:>9.2f}% "
            f"{m['recall']*100:>9.2f}% "
            f"{m['f1_score']*100:>9.2f}%"
        )
    print("-" * 82)
    print(f"Best-performing model: {results['best_model_name']}")
    print(f"Saved results to: {EVALUATION_RESULTS_PATH}")
