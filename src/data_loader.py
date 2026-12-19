"""Dataset download, loading, exploration, and cleaning for UCI Heart Disease."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from typing import Any

import pandas as pd

from src.config import (
    CLEANED_DATASET_PATH,
    DATA_DIR,
    EXTRACTED_DIR,
    NAMES_FILE_PATH,
    RAW_COLUMNS,
    RAW_DATASET_PATH,
    RAW_DIR,
    SELECTED_FEATURES,
    TARGET_COLUMN,
    UCI_ARCHIVE_PATH,
    UCI_PAGE_URL,
    UCI_ZIP_URL,
)


def download_uci_dataset(force: bool = False) -> None:
    """Download and extract the official UCI Heart Disease dataset (ID 45)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if force or not UCI_ARCHIVE_PATH.exists():
        urllib.request.urlretrieve(UCI_ZIP_URL, UCI_ARCHIVE_PATH)

    if force or not EXTRACTED_DIR.exists():
        EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(UCI_ARCHIVE_PATH, "r") as archive:
            archive.extractall(EXTRACTED_DIR)

    extracted_cleveland = EXTRACTED_DIR / "processed.cleveland.data"
    extracted_names = EXTRACTED_DIR / "heart-disease.names"

    if not extracted_cleveland.exists():
        raise FileNotFoundError(
            "Expected 'processed.cleveland.data' was not found in the official UCI archive."
        )

    if force or not RAW_DATASET_PATH.exists():
        shutil.copy2(extracted_cleveland, RAW_DATASET_PATH)

    if extracted_names.exists() and (force or not NAMES_FILE_PATH.exists()):
        shutil.copy2(extracted_names, NAMES_FILE_PATH)


def load_raw_dataset() -> pd.DataFrame:
    """Load the official UCI processed Cleveland dataset with '?' treated as missing."""
    if not RAW_DATASET_PATH.exists():
        download_uci_dataset()

    df = pd.read_csv(
        RAW_DATASET_PATH,
        header=None,
        names=RAW_COLUMNS,
        na_values=["?", ""],
    )
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def inspect_all_uci_versions() -> list[dict[str, Any]]:
    """Summarize the four official processed UCI files to document file selection."""
    files = [
        ("processed.cleveland.data", "Cleveland Clinic Foundation"),
        ("processed.hungarian.data", "Hungarian Institute of Cardiology"),
        ("processed.switzerland.data", "University Hospital, Zurich"),
        ("processed.va.data", "V.A. Medical Center, Long Beach"),
    ]
    summaries: list[dict[str, Any]] = []
    for filename, institution in files:
        path = EXTRACTED_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, header=None, names=RAW_COLUMNS, na_values=["?", ""])
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        missing_in_six = int(df[SELECTED_FEATURES].isna().sum().sum())
        missing_in_all = int(df.isna().sum().sum())
        zero_chol = int((df["chol"] == 0).sum())
        zero_bp = int((df["trestbps"] == 0).sum())
        duplicates = int(df.duplicated().sum())
        summaries.append(
            {
                "file": filename,
                "institution": institution,
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "missing_all_14": missing_in_all,
                "missing_selected_6": missing_in_six,
                "zero_chol": zero_chol,
                "zero_trestbps": zero_bp,
                "duplicate_rows": duplicates,
                "selected": filename == "processed.cleveland.data",
            }
        )
    return summaries


def prepare_dataset(raw_df: pd.DataFrame, save_cleaned: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Prepare the prescribed six features and binary target variable.

    Note: Missing-value imputation, scaling, and categorical encoding are performed
    inside the Scikit-learn Pipeline fitted ONLY on the training split to prevent
    data leakage.
    """
    df = raw_df.copy()

    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])
    missing_all_14 = {k: int(v) for k, v in df.isna().sum().items() if int(v) > 0}
    missing_selected_6 = {
        col: int(df[col].isna().sum()) for col in SELECTED_FEATURES if int(df[col].isna().sum()) > 0
    }
    duplicate_rows_raw = int(df.duplicated().sum())

    # Remove exact duplicate rows if any exist
    df = df.drop_duplicates().reset_index(drop=True)

    # Drop rows with missing target value (none in Cleveland)
    df = df.dropna(subset=["num"]).reset_index(drop=True)

    num_distribution = {
        str(int(k)): int(v) for k, v in df["num"].value_counts().sort_index().items()
    }

    # Convert original num (0 = no disease, 1-4 = disease present) to binary target
    df[TARGET_COLUMN] = (df["num"] > 0).astype(int)

    cleaned_df = df[SELECTED_FEATURES + [TARGET_COLUMN]].copy()
    cleaned_df["age"] = cleaned_df["age"].round().astype("Int64")
    cleaned_df["sex"] = cleaned_df["sex"].round().astype("Int64")
    cleaned_df["cp"] = cleaned_df["cp"].round().astype("Int64")
    cleaned_df["trestbps"] = cleaned_df["trestbps"].astype(float)
    cleaned_df["chol"] = cleaned_df["chol"].astype(float)
    cleaned_df["thalach"] = cleaned_df["thalach"].astype(float)

    if save_cleaned:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(CLEANED_DATASET_PATH, index=False)

    binary_dist = {
        str(int(k)): int(v)
        for k, v in cleaned_df[TARGET_COLUMN].value_counts().sort_index().items()
    }

    summary: dict[str, Any] = {
        "source_name": "UCI Heart Disease Dataset (Cleveland Processed)",
        "source_url": UCI_PAGE_URL,
        "selected_file": "processed.cleveland.data",
        "selection_reason": (
            "The Cleveland processed file is the canonical UCI Heart Disease benchmark "
            "cited in the official documentation (heart-disease.names). It contains 303 "
            "unique patient records with 0 duplicate rows, 0 missing values across the "
            "six required features, 0 impossible zero readings for blood pressure or "
            "cholesterol, and a balanced binary class distribution."
        ),
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "cleaned_rows": int(len(cleaned_df)),
        "selected_features": SELECTED_FEATURES,
        "duplicate_rows_removed": duplicate_rows_raw,
        "missing_values_all_14": missing_all_14,
        "missing_values_selected_6": missing_selected_6,
        "original_num_distribution": num_distribution,
        "binary_target_distribution": binary_dist,
        "feature_stats": {
            col: {
                "min": round(float(cleaned_df[col].min()), 2),
                "max": round(float(cleaned_df[col].max()), 2),
                "mean": round(float(cleaned_df[col].mean()), 2),
                "median": round(float(cleaned_df[col].median()), 2),
                "std": round(float(cleaned_df[col].std()), 2),
            }
            for col in SELECTED_FEATURES
        },
        "uci_versions_compared": inspect_all_uci_versions(),
    }

    return cleaned_df, summary


def load_cleaned_dataset() -> pd.DataFrame:
    """Load cleaned dataset from disk, building it from raw UCI data if absent."""
    if not CLEANED_DATASET_PATH.exists():
        raw_df = load_raw_dataset()
        cleaned_df, _ = prepare_dataset(raw_df, save_cleaned=True)
        return cleaned_df
    return pd.read_csv(CLEANED_DATASET_PATH)
