"""Evaluation metrics, best-model selection, and reusable healthcare-themed charts."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import CP_LABELS, RANDOM_STATE

# Healthcare blue & teal palette
PRIMARY_BLUE = "#0F4C81"
SECONDARY_BLUE = "#0284C7"
PRIMARY_TEAL = "#0D9488"
SOFT_TEAL = "#5EEAD4"
SLATE_TEXT = "#1E293B"
MUTED_TEXT = "#64748B"
GRID_COLOR = "#E2E8F0"
HIGHLIGHT_COLOR = "#0F766E"


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set and summarize 5-fold train CV."""
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    # 5-fold stratified CV on training split only (for stability insight, never uses test set)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        n_jobs=1,
    )

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cv_train_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
        "cv_train_accuracy_std": float(np.std(cv_scores["test_accuracy"])),
        "cv_train_f1_mean": float(np.mean(cv_scores["test_f1"])),
        "cv_train_f1_std": float(np.std(cv_scores["test_f1"])),
    }


def select_best_model(model_results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Select the best-performing model from actual test-set metrics.

    Selection rule: highest F1-Score, with tie-breakers Accuracy, Recall, Precision.
    """
    if not model_results:
        raise ValueError("Cannot select best model from an empty results list.")

    return max(
        model_results,
        key=lambda r: (
            round(r["f1_score"], 6),
            round(r["accuracy"], 6),
            round(r["recall"], 6),
            round(r["precision"], 6),
        ),
    )


def build_metrics_dataframe(model_results: list[dict[str, Any]], best_model_name: str) -> pd.DataFrame:
    """Convert raw evaluation JSON records into a presentation-ready DataFrame."""
    rows = []
    for r in model_results:
        rows.append(
            {
                "Algorithm": r["model_name"],
                "Accuracy (%)": round(r["accuracy"] * 100, 2),
                "Precision (%)": round(r["precision"] * 100, 2),
                "Recall (%)": round(r["recall"] * 100, 2),
                "F1-Score (%)": round(r["f1_score"] * 100, 2),
                "Train 5-Fold CV F1 (%)": round(r["cv_train_f1_mean"] * 100, 2),
                "Status": "Best Model" if r["model_name"] == best_model_name else "Evaluated",
            }
        )
    df = pd.DataFrame(rows).sort_values(
        by=["F1-Score (%)", "Accuracy (%)"], ascending=False
    ).reset_index(drop=True)
    return df


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=SLATE_TEXT, labelsize=9.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color=GRID_COLOR)
    ax.set_axisbelow(True)


def plot_accuracy_comparison(model_results: list[dict[str, Any]], best_model_name: str) -> plt.Figure:
    """Create a horizontal/vertical accuracy bar chart highlighting the best model."""
    ordered = sorted(model_results, key=lambda r: r["accuracy"], reverse=True)
    short_names = [
        r["model_name"]
        .replace("K-Nearest Neighbors (KNN)", "KNN")
        .replace("Support Vector Machine (SVM)", "SVM")
        for r in ordered
    ]
    values = [r["accuracy"] * 100 for r in ordered]
    colors = [
        PRIMARY_TEAL if r["model_name"] == best_model_name else PRIMARY_BLUE
        for r in ordered
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.3), facecolor="#FFFFFF")
    bars = ax.bar(short_names, values, color=colors, width=0.58, edgecolor="none", zorder=3)
    _style_axis(ax)

    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Accuracy (%)", color=SLATE_TEXT, fontsize=10, fontweight="bold")
    ax.set_title(
        "Test Set Accuracy Comparison Across All Five Algorithms",
        color=SLATE_TEXT,
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    for bar, val, r in zip(bars, values, ordered):
        tag = f"{val:.1f}%"
        if r["model_name"] == best_model_name:
            tag += "\n(Best)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            tag,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=HIGHLIGHT_COLOR if r["model_name"] == best_model_name else SLATE_TEXT,
        )

    plt.xticks(fontsize=9.5, fontweight="normal")
    plt.tight_layout()
    return fig


def plot_prf_comparison(model_results: list[dict[str, Any]]) -> plt.Figure:
    """Create a grouped bar chart comparing Precision, Recall, and F1-Score."""
    ordered = sorted(model_results, key=lambda r: r["f1_score"], reverse=True)
    short_names = [
        r["model_name"]
        .replace("K-Nearest Neighbors (KNN)", "KNN")
        .replace("Support Vector Machine (SVM)", "SVM")
        for r in ordered
    ]
    x = np.arange(len(short_names))
    width = 0.25

    precision_vals = [r["precision"] * 100 for r in ordered]
    recall_vals = [r["recall"] * 100 for r in ordered]
    f1_vals = [r["f1_score"] * 100 for r in ordered]

    fig, ax = plt.subplots(figsize=(9.0, 4.5), facecolor="#FFFFFF")
    b1 = ax.bar(x - width, precision_vals, width, label="Precision", color=PRIMARY_BLUE, zorder=3)
    b2 = ax.bar(x, recall_vals, width, label="Recall", color=SECONDARY_BLUE, zorder=3)
    b3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color=PRIMARY_TEAL, zorder=3)
    _style_axis(ax)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", color=SLATE_TEXT, fontsize=10, fontweight="bold")
    ax.set_title(
        "Precision, Recall & F1-Score Comparison (Held-Out Test Set)",
        color=SLATE_TEXT,
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor=GRID_COLOR, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=SLATE_TEXT,
            )

    plt.tight_layout()
    return fig


def plot_single_confusion_matrix(result: dict[str, Any], is_best: bool = False) -> plt.Figure:
    """Create a styled confusion matrix heatmap for a single algorithm."""
    cm = np.array(result["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(3.8, 3.3), facecolor="#FFFFFF")

    cmap = sns.light_palette(PRIMARY_TEAL if is_best else PRIMARY_BLUE, as_cmap=True)
    sns.heatmap(
        cm,
        annot=False,
        cmap=cmap,
        cbar=False,
        linewidths=1.8,
        linecolor="#FFFFFF",
        square=True,
        ax=ax,
    )

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    max_val = max(cm.max(), 1)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "#FFFFFF" if val > max_val * 0.55 else SLATE_TEXT
            ax.text(
                j + 0.5,
                i + 0.43,
                f"{val}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                j + 0.5,
                i + 0.72,
                cell_tags[i][j],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="normal",
                color=text_color,
            )

    title = result["model_name"].replace("K-Nearest Neighbors (KNN)", "KNN").replace(
        "Support Vector Machine (SVM)", "SVM"
    )
    if is_best:
        title += " ★ Best"
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=HIGHLIGHT_COLOR if is_best else PRIMARY_BLUE, pad=8)
    ax.set_xlabel("Predicted Class", fontsize=9, color=SLATE_TEXT, labelpad=6)
    ax.set_ylabel("Actual Class", fontsize=9, color=SLATE_TEXT, labelpad=6)
    ax.set_xticklabels(["No Disease (0)", "Disease (1)"], fontsize=8.5, color=SLATE_TEXT)
    ax.set_yticklabels(["No Disease (0)", "Disease (1)"], fontsize=8.5, color=SLATE_TEXT, rotation=90, va="center")
    plt.tight_layout()
    return fig


def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot binary target class distribution in the UCI Cleveland dataset."""
    counts = df["target"].value_counts().sort_index()
    labels = ["No Heart Disease (0)", "Heart Disease Present (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]

    fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor="#FFFFFF")
    bars = ax.bar(labels, values, color=[PRIMARY_BLUE, PRIMARY_TEAL], width=0.52, zorder=3)
    _style_axis(ax)
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_ylabel("Number of Patients", fontsize=9.5, fontweight="bold", color=SLATE_TEXT)
    ax.set_title("UCI Cleveland Binary Class Distribution", fontsize=11, fontweight="bold", color=SLATE_TEXT, pad=10)
    total = max(sum(values), 1)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 4,
            f"{val} ({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=SLATE_TEXT,
        )
    plt.tight_layout()
    return fig


def plot_cp_disease_rate(df: pd.DataFrame) -> plt.Figure:
    """Plot heart disease prevalence across the four chest pain types."""
    grouped = df.groupby("cp")["target"].agg(["count", "mean"]).reset_index()
    grouped["label"] = grouped["cp"].map(CP_LABELS)
    grouped["pct"] = grouped["mean"] * 100

    fig, ax = plt.subplots(figsize=(5.4, 3.4), facecolor="#FFFFFF")
    bars = ax.bar(grouped["label"], grouped["pct"], color=SECONDARY_BLUE, width=0.55, zorder=3)
    _style_axis(ax)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Heart Disease Rate (%)", fontsize=9.5, fontweight="bold", color=SLATE_TEXT)
    ax.set_title("Heart Disease Rate by Chest Pain Type", fontsize=11, fontweight="bold", color=SLATE_TEXT, pad=10)
    plt.xticks(fontsize=8.3, rotation=10)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row["pct"] + 2.5,
            f"{row['pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=SLATE_TEXT,
        )
    plt.tight_layout()
    return fig


def plot_patient_vs_cohort(patient_values: dict[str, float], df: pd.DataFrame) -> plt.Figure:
    """Show the entered patient's continuous values relative to UCI Cleveland cohort distributions."""
    metrics = [
        ("age", "Age (yrs)"),
        ("trestbps", "Resting BP (mm Hg)"),
        ("chol", "Cholesterol (mg/dL)"),
        ("thalach", "Max Heart Rate (bpm)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 4.7), facecolor="#FFFFFF")
    axes = axes.flatten()

    for ax, (col, label) in zip(axes, metrics):
        no_disease = df[df["target"] == 0][col].dropna()
        disease = df[df["target"] == 1][col].dropna()
        ax.hist(no_disease, bins=14, alpha=0.5, color=PRIMARY_BLUE, label="No Disease (0)")
        ax.hist(disease, bins=14, alpha=0.5, color=PRIMARY_TEAL, label="Disease (1)")
        ax.axvline(
            patient_values[col],
            color="#DC2626",
            linewidth=2.2,
            linestyle="--",
            label=f"Patient: {patient_values[col]:.0f}",
        )
        ax.set_title(label, fontsize=10, fontweight="bold", color=SLATE_TEXT)
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID_COLOR)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.tick_params(labelsize=8, colors=MUTED_TEXT)
        ax.legend(fontsize=7.3, frameon=False, loc="upper right")

    plt.suptitle(
        "Patient Profile Compared to UCI Cleveland Dataset Distributions",
        fontsize=11.5,
        fontweight="bold",
        color=SLATE_TEXT,
        y=1.01,
    )
    plt.tight_layout()
    return fig
