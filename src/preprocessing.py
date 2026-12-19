"""Leak-free preprocessing pipeline, train-test split, and patient input validation."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CP_LABELS,
    INPUT_RANGES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SELECTED_FEATURES,
    SEX_LABELS,
    TARGET_COLUMN,
    TEST_SIZE,
)


def build_preprocessor() -> ColumnTransformer:
    """
    Create a Scikit-learn ColumnTransformer for the six prescribed features.

    - Numeric features (age, trestbps, chol, thalach): median imputation + StandardScaler.
    - Binary feature (sex): most-frequent imputation (values remain 0 or 1).
    - Nominal categorical feature (cp): most-frequent imputation + OneHotEncoder (categories 1-4).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[[1, 2, 3, 4]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test splitting before any preprocessing is fitted."""
    X = df[SELECTED_FEATURES].copy()
    for col in SELECTED_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def validate_patient_input(
    age: float,
    sex: int,
    cp: int,
    trestbps: float,
    chol: float,
    thalach: float,
) -> tuple[bool, list[str]]:
    """Validate patient form inputs against expected categories and realistic clinical bounds."""
    errors: list[str] = []

    numeric_checks = [
        ("Age", age, INPUT_RANGES["age"], "years"),
        ("Resting Blood Pressure", trestbps, INPUT_RANGES["trestbps"], "mm Hg"),
        ("Cholesterol", chol, INPUT_RANGES["chol"], "mg/dL"),
        ("Maximum Heart Rate", thalach, INPUT_RANGES["thalach"], "bpm"),
    ]
    for label, value, (low, high), unit in numeric_checks:
        if value is None or pd.isna(value):
            errors.append(f"{label} is required.")
        elif not (low <= float(value) <= high):
            errors.append(f"{label} must be between {low} and {high} {unit}.")

    if sex not in SEX_LABELS:
        errors.append("Gender must be Female (0) or Male (1).")

    if cp not in CP_LABELS:
        errors.append("Chest Pain Type must be one of the four UCI categories (1–4).")

    return len(errors) == 0, errors


def build_patient_dataframe(
    age: float,
    sex: int,
    cp: int,
    trestbps: float,
    chol: float,
    thalach: float,
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training feature schema."""
    return pd.DataFrame(
        [
            {
                "age": float(age),
                "sex": int(sex),
                "cp": int(cp),
                "trestbps": float(trestbps),
                "chol": float(chol),
                "thalach": float(thalach),
            }
        ],
        columns=SELECTED_FEATURES,
    )
