"""Heart Disease Prediction System Using Machine Learning — Streamlit Web Application."""

from __future__ import annotations

import json
import warnings
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from src.config import (
    ALGORITHM_DESCRIPTIONS,
    BEST_MODEL_PATH,
    CP_LABELS,
    DATASET_SUMMARY_PATH,
    EVALUATION_RESULTS_PATH,
    FEATURE_DISPLAY_NAMES,
    INPUT_RANGES,
    MODEL_SLUGS,
    MODELS_DIR,
    SEX_LABELS,
    UCI_PAGE_URL,
)
from src.data_loader import load_cleaned_dataset
from src.evaluate_models import (
    build_metrics_dataframe,
    plot_accuracy_comparison,
    plot_cp_disease_rate,
    plot_patient_vs_cohort,
    plot_prf_comparison,
    plot_single_confusion_matrix,
    plot_target_distribution,
)
from src.preprocessing import build_patient_dataframe, validate_patient_input
from src.train_models import train_and_evaluate_all

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="auto",
)

NAV_OPTIONS = [
    "Home Dashboard",
    "Heart Disease Prediction",
    "Model Comparison",
    "About the Project",
]

# Authentic held-out UCI Cleveland test-set records for optional quick demo entry.
# No prediction is hardcoded; selecting one only fills the form inputs.
SAMPLE_NEGATIVE = {
    "age": 54,
    "sex": 0,
    "cp": 3,
    "trestbps": 110,
    "chol": 214,
    "thalach": 158,
    "label": "UCI Test Row #162 (Actual: No Heart Disease)",
}

SAMPLE_POSITIVE = {
    "age": 54,
    "sex": 1,
    "cp": 4,
    "trestbps": 122,
    "chol": 286,
    "thalach": 116,
    "label": "UCI Test Row #235 (Actual: Heart Disease Present)",
}


def inject_custom_css() -> None:
    """Apply clean healthcare-themed styling with white background, blue and teal accents."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #FFFFFF;
                color: #1E293B;
                font-family: "Segoe UI", "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
            }
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 100%);
                border-right: 1px solid #E2E8F0;
            }
            .block-container {
                padding-top: 1.6rem;
                padding-bottom: 2.5rem;
                max-width: 1200px;
            }
            .sidebar-brand {
                background: linear-gradient(135deg, #0F4C81 0%, #0D9488 100%);
                color: #FFFFFF;
                padding: 1.15rem 1.1rem;
                border-radius: 14px;
                margin-bottom: 1.1rem;
                box-shadow: 0 6px 18px rgba(15, 76, 129, 0.16);
            }
            .sidebar-brand h2 {
                margin: 0;
                font-size: 1.18rem;
                font-weight: 700;
                color: #FFFFFF;
                letter-spacing: -0.01em;
            }
            .sidebar-brand p {
                margin: 0.3rem 0 0 0;
                font-size: 0.8rem;
                color: #E0F2FE;
                line-height: 1.35;
            }
            .sidebar-meta {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 0.85rem 0.95rem;
                margin-top: 1.2rem;
                font-size: 0.82rem;
                color: #475569;
                line-height: 1.5;
            }
            .sidebar-meta strong {
                color: #0F4C81;
            }
            .hero-card {
                background: linear-gradient(135deg, #0F4C81 0%, #0369A1 55%, #0D9488 100%);
                color: #FFFFFF;
                border-radius: 18px;
                padding: 2.2rem 2.3rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 14px 30px rgba(15, 76, 129, 0.16);
            }
            .hero-badge {
                display: inline-block;
                background: rgba(255, 255, 255, 0.18);
                border: 1px solid rgba(255, 255, 255, 0.32);
                color: #F0FDFA;
                padding: 0.28rem 0.8rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.03em;
                text-transform: uppercase;
                margin-bottom: 0.85rem;
            }
            .hero-card h1 {
                margin: 0 0 0.65rem 0;
                font-size: 2.05rem;
                font-weight: 800;
                color: #FFFFFF;
                line-height: 1.2;
                letter-spacing: -0.02em;
            }
            .hero-card p {
                margin: 0;
                font-size: 1.01rem;
                color: #E0F2FE;
                max-width: 780px;
                line-height: 1.6;
            }
            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid #0F4C81;
                border-radius: 14px;
                padding: 1.15rem 1.2rem;
                height: 100%;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            }
            .kpi-card.teal {
                border-top-color: #0D9488;
            }
            .kpi-card.sky {
                border-top-color: #0284C7;
            }
            .kpi-label {
                font-size: 0.8rem;
                font-weight: 600;
                color: #64748B;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }
            .kpi-value {
                font-size: 1.78rem;
                font-weight: 800;
                color: #0F4C81;
                line-height: 1.15;
                margin-bottom: 0.25rem;
            }
            .kpi-card.teal .kpi-value {
                color: #0F766E;
            }
            .kpi-sub {
                font-size: 0.82rem;
                color: #64748B;
            }
            .section-heading {
                font-size: 1.32rem;
                font-weight: 700;
                color: #0F4C81;
                margin: 1.5rem 0 0.7rem 0;
                padding-bottom: 0.35rem;
                border-bottom: 2px solid #E2E8F0;
            }
            .info-card {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 1.25rem 1.35rem;
                height: 100%;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            }
            .info-card h3 {
                margin: 0 0 0.5rem 0;
                font-size: 1.05rem;
                font-weight: 700;
                color: #0F4C81;
            }
            .info-card p, .info-card li {
                font-size: 0.92rem;
                color: #334155;
                line-height: 1.55;
            }
            .step-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 4px solid #0D9488;
                border-radius: 12px;
                padding: 1rem 1.1rem;
                height: 100%;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            }
            .step-num {
                display: inline-block;
                background: #CCFBF1;
                color: #0F766E;
                font-weight: 700;
                font-size: 0.76rem;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
                margin-bottom: 0.45rem;
            }
            .step-card h4 {
                margin: 0 0 0.3rem 0;
                font-size: 0.98rem;
                color: #0F4C81;
                font-weight: 700;
            }
            .step-card p {
                margin: 0;
                font-size: 0.85rem;
                color: #475569;
                line-height: 1.48;
            }
            .best-banner {
                background: linear-gradient(135deg, #F0FDFA 0%, #EFF6FF 100%);
                border: 1.5px solid #0D9488;
                border-radius: 16px;
                padding: 1.35rem 1.6rem;
                margin-bottom: 1.3rem;
            }
            .best-pill {
                display: inline-block;
                background: #0D9488;
                color: #FFFFFF;
                font-size: 0.75rem;
                font-weight: 700;
                padding: 0.22rem 0.72rem;
                border-radius: 999px;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.45rem;
            }
            .best-banner h2 {
                margin: 0 0 0.25rem 0;
                color: #0F4C81;
                font-size: 1.5rem;
                font-weight: 800;
            }
            .best-banner p {
                margin: 0;
                color: #334155;
                font-size: 0.92rem;
                line-height: 1.5;
            }
            .result-card {
                border-radius: 16px;
                padding: 1.5rem 1.7rem;
                margin: 1.1rem 0 1rem 0;
                box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07);
            }
            .result-positive {
                background: linear-gradient(135deg, #FEF2F2 0%, #FFF7ED 100%);
                border: 2px solid #DC2626;
            }
            .result-negative {
                background: linear-gradient(135deg, #F0FDFA 0%, #ECFDF5 100%);
                border: 2px solid #0D9488;
            }
            .result-tag {
                font-size: 0.76rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                padding: 0.22rem 0.72rem;
                border-radius: 999px;
                display: inline-block;
                margin-bottom: 0.55rem;
            }
            .result-positive .result-tag {
                background: #FEE2E2;
                color: #991B1B;
            }
            .result-negative .result-tag {
                background: #CCFBF1;
                color: #0F766E;
            }
            .result-card h2 {
                margin: 0 0 0.4rem 0;
                font-size: 1.65rem;
                font-weight: 800;
            }
            .result-positive h2 {
                color: #991B1B;
            }
            .result-negative h2 {
                color: #0F766E;
            }
            .result-card p {
                margin: 0.22rem 0;
                color: #334155;
                font-size: 0.94rem;
                line-height: 1.55;
            }
            .disclaimer-box {
                background: #FFFBEB;
                border: 1px solid #FCD34D;
                border-left: 5px solid #D97706;
                border-radius: 10px;
                padding: 0.85rem 1.05rem;
                margin-top: 1.2rem;
                font-size: 0.86rem;
                color: #78350F;
                line-height: 1.5;
            }
            .algo-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 4px solid #0F4C81;
                border-radius: 12px;
                padding: 1rem 1.15rem;
                margin-bottom: 0.75rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            }
            .algo-card h4 {
                margin: 0 0 0.28rem 0;
                font-size: 1.0rem;
                font-weight: 700;
                color: #0F4C81;
            }
            .algo-card p {
                margin: 0;
                font-size: 0.9rem;
                color: #475569;
                line-height: 1.52;
            }
            .chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin-top: 0.75rem;
            }
            .chip {
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 999px;
                padding: 0.28rem 0.75rem;
                font-size: 0.82rem;
                color: #334155;
                font-weight: 600;
            }
            .page-title {
                margin: 0 0 0.25rem 0;
                font-size: 1.82rem;
                font-weight: 800;
                color: #0F4C81;
                letter-spacing: -0.02em;
            }
            .page-subtitle {
                margin: 0 0 1.25rem 0;
                font-size: 0.98rem;
                color: #64748B;
                line-height: 1.5;
            }
            div.stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #0F4C81 0%, #0D9488 100%);
                border: none;
                color: #FFFFFF;
                font-weight: 700;
                letter-spacing: 0.02em;
                border-radius: 10px;
                padding: 0.65rem 1.2rem;
                box-shadow: 0 6px 14px rgba(13, 148, 136, 0.22);
            }
            div.stButton > button[kind="primary"]:hover {
                filter: brightness(1.05);
            }
            div.stFormSubmitButton > button {
                background: linear-gradient(135deg, #0F4C81 0%, #0D9488 100%);
                border: none;
                color: #FFFFFF;
                font-weight: 700;
                font-size: 0.98rem;
                letter-spacing: 0.03em;
                border-radius: 10px;
                padding: 0.75rem 1.4rem;
                box-shadow: 0 6px 16px rgba(15, 76, 129, 0.22);
            }
            div.stFormSubmitButton > button:hover {
                filter: brightness(1.06);
                color: #FFFFFF;
            }
            .cm-caption {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.45rem 0.65rem;
                font-size: 0.79rem;
                color: #475569;
                text-align: center;
                margin-top: -0.35rem;
                margin-bottom: 0.85rem;
            }
            /* Mobile & tablet responsiveness */
            .stDataFrame {
                overflow-x: auto;
            }
            @media (max-width: 768px) {
                .block-container {
                    padding-top: 1.1rem;
                    padding-left: 0.85rem;
                    padding-right: 0.85rem;
                    padding-bottom: 2rem;
                }
                .hero-card {
                    padding: 1.35rem 1.2rem;
                    border-radius: 14px;
                    margin-bottom: 1rem;
                }
                .hero-card h1 {
                    font-size: 1.42rem;
                    line-height: 1.25;
                }
                .hero-card p {
                    font-size: 0.92rem;
                    line-height: 1.5;
                }
                .page-title {
                    font-size: 1.42rem;
                }
                .page-subtitle {
                    font-size: 0.9rem;
                    margin-bottom: 0.9rem;
                }
                .kpi-card {
                    padding: 0.95rem 1rem;
                    margin-bottom: 0.55rem;
                }
                .kpi-value {
                    font-size: 1.42rem;
                }
                .info-card, .step-card, .algo-card {
                    padding: 0.95rem 1rem;
                    margin-bottom: 0.6rem;
                }
                .best-banner {
                    padding: 1.05rem 1.1rem;
                }
                .best-banner h2 {
                    font-size: 1.24rem;
                }
                .result-card {
                    padding: 1.1rem 1.1rem;
                }
                .result-card h2 {
                    font-size: 1.32rem;
                }
                .chip {
                    font-size: 0.76rem;
                    padding: 0.22rem 0.62rem;
                }
                .section-heading {
                    font-size: 1.12rem;
                    margin: 1.15rem 0 0.55rem 0;
                }
                div.stButton > button,
                div.stFormSubmitButton > button {
                    min-height: 2.75rem;
                    font-size: 0.92rem;
                }
            }
            @media (max-width: 480px) {
                .hero-card h1 {
                    font-size: 1.28rem;
                }
                .kpi-value {
                    font-size: 1.3rem;
                }
                .hero-badge {
                    font-size: 0.7rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_saved_models() -> dict[str, Any]:
    """Load all five saved Joblib pipelines and best model, validating scikit-learn compatibility."""
    models: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        for model_name, slug in MODEL_SLUGS.items():
            path = MODELS_DIR / f"{slug}.joblib"
            if not path.exists():
                raise FileNotFoundError(f"Missing saved model file: {path}")
            models[model_name] = joblib.load(path)
        models["__best__"] = joblib.load(BEST_MODEL_PATH)
    return models


@st.cache_resource
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """
    Load saved evaluation JSON, dataset summary, cleaned dataset, and all five Joblib models.

    Cloud safety: If artifacts are missing or were serialized with a different scikit-learn
    version (e.g., on Streamlit Community Cloud), automatically retrain the exact same five
    prescribed pipelines from the committed official UCI Cleveland dataset once on startup.
    """
    needs_rebuild = (
        not EVALUATION_RESULTS_PATH.exists()
        or not DATASET_SUMMARY_PATH.exists()
        or not BEST_MODEL_PATH.exists()
    )

    models: dict[str, Any] | None = None
    if not needs_rebuild:
        try:
            models = _load_saved_models()
        except (
            InconsistentVersionWarning,
            FileNotFoundError,
            ValueError,
            AttributeError,
            ModuleNotFoundError,
            EOFError,
            KeyError,
            TypeError,
        ):
            needs_rebuild = True

    if needs_rebuild or models is None:
        train_and_evaluate_all()
        models = _load_saved_models()

    evaluation = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
    dataset_summary = json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))
    cleaned_df = load_cleaned_dataset()

    return evaluation, dataset_summary, cleaned_df, models


def navigate_to(page_name: str) -> None:
    """Callback to switch active sidebar section."""
    st.session_state["nav_page"] = page_name


def load_sample_profile(sample: dict[str, Any]) -> None:
    """Populate prediction form defaults with an authentic UCI test record."""
    st.session_state["input_age"] = int(sample["age"])
    st.session_state["input_sex"] = int(sample["sex"])
    st.session_state["input_cp"] = int(sample["cp"])
    st.session_state["input_trestbps"] = int(sample["trestbps"])
    st.session_state["input_chol"] = int(sample["chol"])
    st.session_state["input_thalach"] = int(sample["thalach"])
    st.session_state["active_sample_note"] = sample["label"]


def init_form_defaults() -> None:
    """Ensure prediction form keys exist in session state."""
    defaults = {
        "input_age": 54,
        "input_sex": 1,
        "input_cp": 3,
        "input_trestbps": 130,
        "input_chol": 240,
        "input_thalach": 150,
        "active_sample_note": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_disclaimer() -> None:
    """Display the academic project disclaimer consistently."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Academic Disclaimer:</strong> This application is developed strictly as an
            academic Machine Learning case study using the UCI Heart Disease Dataset. Its outputs
            are statistical model predictions for educational demonstration only and are
            <strong>not a medical diagnosis</strong>. Always consult a qualified healthcare
            professional for medical advice or diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_dashboard(
    evaluation: dict[str, Any],
    dataset_summary: dict[str, Any],
    cleaned_df: pd.DataFrame,
) -> None:
    """Section 1: Home Dashboard."""
    best_metrics = evaluation["best_model_metrics"]
    best_short = (
        evaluation["best_model_name"]
        .replace("K-Nearest Neighbors (KNN)", "KNN")
        .replace("Support Vector Machine (SVM)", "SVM")
    )

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Academic ML Case Study &bull; UCI Dataset #45</div>
            <h1>Heart Disease Prediction System Using Machine Learning</h1>
            <p>
                An end-to-end clinical data classification dashboard trained on the official
                UCI Cleveland Heart Disease Dataset. It preprocesses six core patient attributes,
                trains and compares five prescribed Machine Learning algorithms, and predicts
                heart disease likelihood using the best-performing trained model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, cta_spacer = st.columns([1.4, 1.4, 2.2])
    with cta_col1:
        st.button(
            "Open Heart Disease Prediction →",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("Heart Disease Prediction",),
        )
    with cta_col2:
        st.button(
            "Explore Model Comparison →",
            width="stretch",
            on_click=navigate_to,
            args=("Model Comparison",),
        )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">UCI Patient Records</div>
                <div class="kpi-value">{dataset_summary['cleaned_rows']}</div>
                <div class="kpi-sub">Cleveland Processed (0 duplicates)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card sky">
                <div class="kpi-label">Clinical Features Used</div>
                <div class="kpi-value">{len(dataset_summary['selected_features'])}</div>
                <div class="kpi-sub">Age, Sex, CP, BP, Chol, Max HR</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">ML Algorithms Trained</div>
                <div class="kpi-value">{len(evaluation['models'])}</div>
                <div class="kpi-sub">LR, KNN, DT, SVM, Random Forest</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card teal">
                <div class="kpi-label">Best Test Accuracy ({best_short})</div>
                <div class="kpi-value">{best_metrics['accuracy']*100:.2f}%</div>
                <div class="kpi-sub">F1-Score: {best_metrics['f1_score']*100:.2f}% ({evaluation['test_samples']} test rows)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Project Objective & Dataset Snapshot</div>', unsafe_allow_html=True)
    obj_col, data_col = st.columns(2)
    with obj_col:
        st.markdown(
            """
            <div class="info-card">
                <h3>Project Objective</h3>
                <p>
                    Build a reliable, transparent Machine Learning system that predicts whether a
                    person is likely to have heart disease using six basic medical attributes:
                    <strong>Age, Gender, Cholesterol, Blood Pressure, Maximum Heart Rate,</strong>
                    and <strong>Chest Pain Type</strong>.
                </p>
                <p style="margin-top:0.6rem;">
                    All five faculty-prescribed classifiers are trained and evaluated fairly on the
                    exact same stratified train/test split using Accuracy, Precision, Recall,
                    F1-Score, and Confusion Matrices.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with data_col:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>Official Dataset Information</h3>
                <p>
                    <strong>Source:</strong>
                    <a href="{UCI_PAGE_URL}" target="_blank" style="color:#0284C7;text-decoration:none;font-weight:600;">
                        UCI Heart Disease Dataset (ID 45)
                    </a>
                </p>
                <p style="margin-top:0.4rem;">
                    <strong>Selected File:</strong> <code>{dataset_summary['selected_file']}</code>
                    ({dataset_summary['raw_rows']} rows, {dataset_summary['raw_columns']} attributes;
                    binary target: <strong>0</strong> = No Disease [{dataset_summary['binary_target_distribution'].get('0', 0)}],
                    <strong>1</strong> = Disease Present [{dataset_summary['binary_target_distribution'].get('1', 0)}]).
                </p>
                <p style="margin-top:0.4rem;">
                    <strong>Target Mapping:</strong> Original <code>num = 0</code> → Class <code>0</code>;
                    <code>num = 1, 2, 3, 4</code> → Class <code>1</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">How the Prediction Process Works</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        (
            "Step 1",
            "Data Acquisition",
            "Load the authentic UCI Cleveland dataset and select the 6 required features plus binary target.",
        ),
        (
            "Step 2",
            "Leak-Free Preprocessing",
            "Split 80/20 first (stratified). Inside each pipeline: impute missing values, scale numerics, and one-hot encode Chest Pain Type.",
        ),
        (
            "Step 3",
            "Train & Evaluate 5 Models",
            "Fit Logistic Regression, KNN, Decision Tree, SVM, and Random Forest. Compare all five on the same 61 held-out test records.",
        ),
        (
            "Step 4",
            "Real-Time Prediction",
            "Pass validated patient form values through the saved best-performing Joblib pipeline to return a genuine prediction.",
        ),
    ]
    for col, (tag, title, desc) in zip((s1, s2, s3, s4), steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{tag}</div>
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading">Dataset Insights (UCI Cleveland Processed)</div>', unsafe_allow_html=True)
    c_left, c_right = st.columns(2)
    with c_left:
        fig1 = plot_target_distribution(cleaned_df)
        st.pyplot(fig1, width="stretch")
        plt.close(fig1)
    with c_right:
        fig2 = plot_cp_disease_rate(cleaned_df)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    render_disclaimer()


def render_prediction_page(
    evaluation: dict[str, Any],
    cleaned_df: pd.DataFrame,
    models: dict[str, Any],
) -> None:
    """Section 2: Interactive Heart Disease Prediction form and real inference output."""
    init_form_defaults()
    best_model_name = evaluation["best_model_name"]
    best_pipeline = models["__best__"]

    st.markdown('<h1 class="page-title">Heart Disease Prediction</h1>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="page-subtitle">Enter the patient\'s six clinical measurements below. '
        f'Submissions are preprocessed and evaluated live using the saved best-performing model: '
        f'<strong>{best_model_name}</strong>.</p>',
        unsafe_allow_html=True,
    )

    # Optional quick-fill buttons with authentic UCI held-out test records
    sample_col1, sample_col2, sample_info = st.columns([1.45, 1.45, 2.1])
    with sample_col1:
        st.button(
            "Load UCI Negative Example",
            width="stretch",
            on_click=load_sample_profile,
            args=(SAMPLE_NEGATIVE,),
            help="Fills the form with authentic UCI Cleveland test row #162.",
        )
    with sample_col2:
        st.button(
            "Load UCI Positive Example",
            width="stretch",
            on_click=load_sample_profile,
            args=(SAMPLE_POSITIVE,),
            help="Fills the form with authentic UCI Cleveland test row #235.",
        )
    with sample_info:
        if st.session_state.get("active_sample_note"):
            st.caption(f"Form populated from **{st.session_state['active_sample_note']}**. Click PREDICT to run the model.")
        else:
            st.caption("Or enter custom patient values directly inside the form below.")

    with st.container(border=True):
        st.markdown("#### Patient Clinical Information Form")
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input(
                    "Age (years)",
                    min_value=int(INPUT_RANGES["age"][0]),
                    max_value=int(INPUT_RANGES["age"][1]),
                    value=int(st.session_state["input_age"]),
                    step=1,
                    help="Patient age in years (UCI Cleveland range: 29–77).",
                )
                sex = st.selectbox(
                    "Gender",
                    options=[1, 0],
                    index=0 if int(st.session_state["input_sex"]) == 1 else 1,
                    format_func=lambda v: SEX_LABELS[v],
                    help="UCI encoding: 1 = Male, 0 = Female.",
                )
                cp_options = [1, 2, 3, 4]
                current_cp = int(st.session_state["input_cp"])
                cp = st.selectbox(
                    "Chest Pain Type",
                    options=cp_options,
                    index=cp_options.index(current_cp) if current_cp in cp_options else 2,
                    format_func=lambda v: f"{v} — {CP_LABELS[v]}",
                    help="Four official UCI Cleveland chest pain categories.",
                )

            with col2:
                trestbps = st.number_input(
                    "Resting Blood Pressure (mm Hg)",
                    min_value=int(INPUT_RANGES["trestbps"][0]),
                    max_value=int(INPUT_RANGES["trestbps"][1]),
                    value=int(st.session_state["input_trestbps"]),
                    step=1,
                    help="Resting blood pressure on hospital admission (UCI range: 94–200 mm Hg).",
                )
                chol = st.number_input(
                    "Cholesterol Level (mg/dL)",
                    min_value=int(INPUT_RANGES["chol"][0]),
                    max_value=int(INPUT_RANGES["chol"][1]),
                    value=int(st.session_state["input_chol"]),
                    step=1,
                    help="Serum cholesterol level in mg/dL (UCI range: 126–564 mg/dL).",
                )
                thalach = st.number_input(
                    "Maximum Heart Rate (bpm)",
                    min_value=int(INPUT_RANGES["thalach"][0]),
                    max_value=int(INPUT_RANGES["thalach"][1]),
                    value=int(st.session_state["input_thalach"]),
                    step=1,
                    help="Maximum heart rate achieved during exercise (UCI range: 71–202 bpm).",
                )

            st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("PREDICT HEART DISEASE", width="stretch")

    if submitted:
        is_valid, errors = validate_patient_input(age, sex, cp, trestbps, chol, thalach)
        if not is_valid:
            for err in errors:
                st.error(err)
        else:
            patient_df = build_patient_dataframe(age, sex, cp, trestbps, chol, thalach)

            # Run real preprocessing + classification pipeline saved via Joblib
            prediction = int(best_pipeline.predict(patient_df)[0])

            # Show authentic model score (decision margin for SVM or class probability if available)
            score_detail = ""
            if hasattr(best_pipeline, "predict_proba"):
                prob_pos = float(best_pipeline.predict_proba(patient_df)[0][1]) * 100
                score_detail = f"Estimated Positive-Class Probability: <strong>{prob_pos:.1f}%</strong>"
            elif hasattr(best_pipeline, "decision_function"):
                margin = float(best_pipeline.decision_function(patient_df)[0])
                score_detail = (
                    f"SVM Decision Margin: <strong>{margin:+.2f}</strong> "
                    f"(values &gt; 0 indicate Disease class; &le; 0 indicate No Disease class)"
                )

            # Persist inputs so form keeps what user submitted
            st.session_state["input_age"] = int(age)
            st.session_state["input_sex"] = int(sex)
            st.session_state["input_cp"] = int(cp)
            st.session_state["input_trestbps"] = int(trestbps)
            st.session_state["input_chol"] = int(chol)
            st.session_state["input_thalach"] = int(thalach)

            if prediction == 1:
                result_class = "result-positive"
                badge_text = "Prediction Result: Class 1"
                headline = "Heart Disease Likely Present"
                explanation = (
                    "Based on the six clinical inputs processed by the trained Machine Learning "
                    "pipeline, the patient profile aligns more closely with records in the UCI "
                    "dataset labeled with heart disease."
                )
            else:
                result_class = "result-negative"
                badge_text = "Prediction Result: Class 0"
                headline = "Heart Disease Not Detected"
                explanation = (
                    "Based on the six clinical inputs processed by the trained Machine Learning "
                    "pipeline, the patient profile aligns more closely with records in the UCI "
                    "dataset labeled with no heart disease."
                )

            st.markdown(
                f"""
                <div class="result-card {result_class}">
                    <div class="result-tag">{badge_text}</div>
                    <h2>{headline}</h2>
                    <p>{explanation}</p>
                    <p style="margin-top:0.65rem;">
                        <strong>Model Used:</strong> {best_model_name}
                        &nbsp;&bull;&nbsp;
                        <strong>Pipeline:</strong> Saved Joblib (<code>models/best_model.joblib</code>)
                    </p>
                    <p>{score_detail}</p>
                    <div class="chip-row">
                        <span class="chip">Age: {int(age)} yrs</span>
                        <span class="chip">Gender: {SEX_LABELS[int(sex)]}</span>
                        <span class="chip">Chest Pain: {CP_LABELS[int(cp)]}</span>
                        <span class="chip">BP: {int(trestbps)} mm Hg</span>
                        <span class="chip">Cholesterol: {int(chol)} mg/dL</span>
                        <span class="chip">Max HR: {int(thalach)} bpm</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Visual context comparing patient inputs against the UCI Cleveland dataset
            st.markdown("#### Patient Profile vs. UCI Cleveland Dataset")
            fig = plot_patient_vs_cohort(
                {
                    "age": float(age),
                    "trestbps": float(trestbps),
                    "chol": float(chol),
                    "thalach": float(thalach),
                },
                cleaned_df,
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            # Supplementary comparison across all 5 saved models on the same input
            with st.expander("View Supplementary Output From All Five Trained Models (For CCA Demonstration)"):
                comp_rows = []
                for m_name in MODEL_SLUGS:
                    m_pipe = models.get(m_name)
                    if m_pipe is None:
                        continue
                    pred = int(m_pipe.predict(patient_df)[0])
                    comp_rows.append(
                        {
                            "Algorithm": m_name,
                            "Prediction Label": "Heart Disease Likely Present" if pred == 1 else "Heart Disease Not Detected",
                            "Binary Class": pred,
                            "Role": "Selected Best Model" if m_name == best_model_name else "Comparison Model",
                        }
                    )
                st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    render_disclaimer()


def render_model_comparison(evaluation: dict[str, Any]) -> None:
    """Section 3: Complete model evaluation and comparison dashboard for CCA demonstration."""
    model_results = evaluation["models"]
    best_name = evaluation["best_model_name"]
    best_metrics = evaluation["best_model_metrics"]

    st.markdown('<h1 class="page-title">Model Performance Comparison</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Actual held-out test-set results across all five prescribed '
        'Machine Learning algorithms trained and evaluated on identical UCI Cleveland data splits.</p>',
        unsafe_allow_html=True,
    )

    # Best-performing model banner
    st.markdown(
        f"""
        <div class="best-banner">
            <div class="best-pill">★ Best-Performing Model (Actual Test Results)</div>
            <h2>{best_name}</h2>
            <p>
                <strong>Accuracy:</strong> {best_metrics['accuracy']*100:.2f}% &nbsp;&bull;&nbsp;
                <strong>Precision:</strong> {best_metrics['precision']*100:.2f}% &nbsp;&bull;&nbsp;
                <strong>Recall:</strong> {best_metrics['recall']*100:.2f}% &nbsp;&bull;&nbsp;
                <strong>F1-Score:</strong> {best_metrics['f1_score']*100:.2f}%
                <br>
                <span style="font-size:0.84rem;color:#475569;">
                    Selection Criterion: {evaluation['selection_criterion']}
                </span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # A. Model performance comparison table
    st.markdown('<div class="section-heading">A. Performance Comparison Table</div>', unsafe_allow_html=True)
    metrics_df = build_metrics_dataframe(model_results, best_name)

    def _highlight_best(row: pd.Series) -> list[str]:
        if row["Status"] == "Best Model":
            return ["background-color: #CCFBF1; color: #0F766E; font-weight: 700;"] * len(row)
        return [""] * len(row)

    styled_df = (
        metrics_df.style.apply(_highlight_best, axis=1)
        .format(
            {
                "Accuracy (%)": "{:.2f}",
                "Precision (%)": "{:.2f}",
                "Recall (%)": "{:.2f}",
                "F1-Score (%)": "{:.2f}",
                "Train 5-Fold CV F1 (%)": "{:.2f}",
            }
        )
    )
    st.dataframe(styled_df, hide_index=True, width="stretch")

    st.caption(
        f"Evaluated on {evaluation['test_samples']} held-out test records "
        f"(Class 0: {evaluation['test_class_distribution']['0']}, "
        f"Class 1: {evaluation['test_class_distribution']['1']}), "
        f"trained on {evaluation['train_samples']} stratified records "
        f"with `random_state={evaluation['random_state']}`. "
        f"Train 5-Fold CV F1 is shown only as a training-set stability reference."
    )

    # B. Accuracy bar chart & C. Precision/Recall/F1 comparison chart
    st.markdown('<div class="section-heading">B. Accuracy Comparison &nbsp;|&nbsp; C. Precision, Recall & F1-Score</div>', unsafe_allow_html=True)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        fig_acc = plot_accuracy_comparison(model_results, best_name)
        st.pyplot(fig_acc, width="stretch")
        plt.close(fig_acc)
    with chart_right:
        fig_prf = plot_prf_comparison(model_results)
        st.pyplot(fig_prf, width="stretch")
        plt.close(fig_prf)

    # D. Individual confusion matrices for all five algorithms
    st.markdown('<div class="section-heading">D. Confusion Matrices (All Five Algorithms)</div>', unsafe_allow_html=True)
    ordered_results = sorted(model_results, key=lambda r: r["f1_score"], reverse=True)

    row1 = st.columns(3)
    for col, res in zip(row1, ordered_results[:3]):
        with col:
            fig_cm = plot_single_confusion_matrix(res, is_best=(res["model_name"] == best_name))
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)
            st.markdown(
                f'<div class="cm-caption">TN={res["tn"]} &bull; FP={res["fp"]} &bull; '
                f'FN={res["fn"]} &bull; TP={res["tp"]}</div>',
                unsafe_allow_html=True,
            )

    _, mid1, mid2, _ = st.columns([0.5, 1.5, 1.5, 0.5])
    for col, res in zip((mid1, mid2), ordered_results[3:]):
        with col:
            fig_cm = plot_single_confusion_matrix(res, is_best=(res["model_name"] == best_name))
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)
            st.markdown(
                f'<div class="cm-caption">TN={res["tn"]} &bull; FP={res["fp"]} &bull; '
                f'FN={res["fn"]} &bull; TP={res["tp"]}</div>',
                unsafe_allow_html=True,
            )

    # E. Evaluation methodology & reading guide for CCA viva
    st.markdown('<div class="section-heading">E. Best-Model Selection & Reproducibility Summary</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>Why {best_name} Was Selected</h3>
                <p>
                    All five models were tested on the exact same {evaluation['test_samples']}
                    unseen patient records. <strong>{best_name}</strong> achieved the highest
                    <strong>F1-Score ({best_metrics['f1_score']*100:.2f}%)</strong> and the highest
                    <strong>Accuracy ({best_metrics['accuracy']*100:.2f}%)</strong>, correctly
                    identifying {best_metrics['tn']} healthy patients (TN) and {best_metrics['tp']}
                    heart disease cases (TP) with only {best_metrics['fp']} false alarms and
                    {best_metrics['fn']} missed cases.
                </p>
                <p style="margin-top:0.5rem;">
                    <em>Note:</em> With 61 test patients (1 sample ≈ 1.64%), 5-fold cross-validation
                    on the training set is also displayed in the table above to show typical
                    variation across different random splits.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>Experimental Setup & Zero Data Leakage</h3>
                <ul>
                    <li><strong>Train / Test Split:</strong> {int((1 - evaluation['test_size']) * 100)}% Train ({evaluation['train_samples']} rows) / {int(evaluation['test_size'] * 100)}% Test ({evaluation['test_samples']} rows)</li>
                    <li><strong>Stratification:</strong> Preserves class balance across train and test sets</li>
                    <li><strong>Random State:</strong> <code>{evaluation['random_state']}</code> (fully reproducible)</li>
                    <li><strong>Pipeline Design:</strong> Imputer, StandardScaler, and OneHotEncoder are fitted strictly on training data inside each Scikit-learn <code>Pipeline</code></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()


def render_about_page(dataset_summary: dict[str, Any], evaluation: dict[str, Any]) -> None:
    """Section 4: Clear, student-friendly documentation for faculty CCA explanation."""
    st.markdown('<h1 class="page-title">About the Project</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">A clear summary of the problem statement, UCI dataset, '
        'preprocessing steps, five prescribed Machine Learning algorithms, and evaluation metrics.</p>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h3>Introduction</h3>
                <p>
                    Heart disease is one of the leading health concerns worldwide. Early awareness
                    using routine clinical measurements can help support timely checkups. This
                    academic project applies Machine Learning to historical patient data from the
                    official UCI repository to classify whether heart disease is likely present.
                </p>
                <h3 style="margin-top:1rem;">Problem Statement</h3>
                <p>
                    Develop a Machine Learning model to predict whether a person is likely to have
                    heart disease using medical information: Age, Gender, Cholesterol, Blood Pressure,
                    Maximum Heart Rate, and Chest Pain Type. Train and compare five classification
                    algorithms using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h3>Project Objectives</h3>
                <ul>
                    <li>Use the official UCI Heart Disease Dataset (no synthetic or Kaggle data).</li>
                    <li>Clean the data, inspect missing values, and convert the target to binary classes (0 vs. 1).</li>
                    <li>Select only the six features stated in the problem statement.</li>
                    <li>Train strictly the five faculty-prescribed ML algorithms using consistent data splits.</li>
                    <li>Prevent data leakage by bundling preprocessing inside Scikit-learn pipelines.</li>
                    <li>Compare all models using real test metrics and deploy the best model in a web app.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Dataset Description & File Selection</div>', unsafe_allow_html=True)
    st.markdown(
        f"The official UCI Heart Disease archive ([archive.ics.uci.edu/dataset/45/heart+disease]({UCI_PAGE_URL})) "
        f"contains four hospital databases. Below is the actual quality comparison we ran across all "
        f"four processed files to justify selecting **`{dataset_summary['selected_file']}`**:"
    )

    if dataset_summary.get("uci_versions_compared"):
        comp_df = pd.DataFrame(dataset_summary["uci_versions_compared"]).rename(
            columns={
                "file": "File",
                "institution": "Institution",
                "rows": "Rows",
                "missing_all_14": "Missing (14 cols)",
                "missing_selected_6": "Missing (6 cols)",
                "zero_chol": "Chol = 0",
                "zero_trestbps": "BP = 0",
                "duplicate_rows": "Duplicates",
                "selected": "Selected?",
            }
        )[
            [
                "File",
                "Institution",
                "Rows",
                "Missing (14 cols)",
                "Missing (6 cols)",
                "Chol = 0",
                "BP = 0",
                "Duplicates",
                "Selected?",
            ]
        ]
        st.dataframe(comp_df, hide_index=True, width="stretch")

    st.info(
        f"**Why Cleveland Processed?** {dataset_summary['selection_reason']} "
        f"Original `num` values: {dataset_summary['original_num_distribution']} "
        f"→ grouped into Binary Target: Class `0` (No Disease) = "
        f"{dataset_summary['binary_target_distribution']['0']} patients, Class `1` "
        f"(Disease Present, original 1–4) = {dataset_summary['binary_target_distribution']['1']} patients."
    )

    st.markdown('<div class="section-heading">Six Features Used</div>', unsafe_allow_html=True)
    feature_rows = [
        ("age", FEATURE_DISPLAY_NAMES["age"], "Patient's age in years", "Median Imputer + StandardScaler"),
        ("sex", FEATURE_DISPLAY_NAMES["sex"], "0 = Female, 1 = Male", "Most-Frequent Imputer (binary 0/1)"),
        ("cp", FEATURE_DISPLAY_NAMES["cp"], "1: Typical, 2: Atypical, 3: Non-Anginal, 4: Asymptomatic", "Most-Frequent Imputer + One-Hot Encoding"),
        ("trestbps", FEATURE_DISPLAY_NAMES["trestbps"], "Resting blood pressure on hospital admission (mm Hg)", "Median Imputer + StandardScaler"),
        ("chol", FEATURE_DISPLAY_NAMES["chol"], "Serum cholesterol level (mg/dL)", "Median Imputer + StandardScaler"),
        ("thalach", FEATURE_DISPLAY_NAMES["thalach"], "Maximum heart rate achieved during exercise (bpm)", "Median Imputer + StandardScaler"),
    ]
    feat_df = pd.DataFrame(feature_rows, columns=["UCI Column", "Feature Name", "Description / Values", "Preprocessing Applied"])
    st.dataframe(feat_df, hide_index=True, width="stretch")

    st.markdown('<div class="section-heading">Five Prescribed Machine Learning Algorithms</div>', unsafe_allow_html=True)
    for idx, (algo_name, description) in enumerate(ALGORITHM_DESCRIPTIONS.items(), start=1):
        st.markdown(
            f"""
            <div class="algo-card">
                <h4>{idx}. {algo_name}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Preprocessing & Training Methodology</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            """
            <div class="info-card">
                <h3>Data Preprocessing Steps</h3>
                <ol>
                    <li>Load <code>processed.cleveland.data</code> with <code>?</code> parsed as missing values.</li>
                    <li>Confirm and remove any exact duplicate rows (0 duplicates in Cleveland).</li>
                    <li>Select only the 6 required features from the 14 available columns.</li>
                    <li>Convert <code>num</code> (0–4) into binary <code>target</code> (0 = No Disease, 1–4 = 1).</li>
                    <li>Use <code>SimpleImputer</code> inside the pipeline to safely handle any missing inputs.</li>
                    <li>Apply <code>OneHotEncoder</code> to Chest Pain Type so categories 1–4 are not misread as an order.</li>
                    <li>Apply <code>StandardScaler</code> to continuous values so KNN, SVM, and Logistic Regression compare features fairly.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>Model Training & Evaluation Rules</h3>
                <ol>
                    <li>Split the dataset first using an 80/20 stratified split (<code>random_state={evaluation['random_state']}</code>): {evaluation['train_samples']} train rows and {evaluation['test_samples']} test rows.</li>
                    <li>Wrap preprocessing and each classifier in a Scikit-learn <code>Pipeline</code> so the test set is never seen during scaling or encoding.</li>
                    <li>Train strictly the 5 prescribed classifiers on the same training set.</li>
                    <li>Evaluate every model on the exact same held-out test set.</li>
                    <li>Save each trained pipeline and the best model using <code>joblib</code> for live predictions in the web app.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Evaluation Metrics Explained Simply</div>', unsafe_allow_html=True)
    metric_explain = pd.DataFrame(
        [
            ("Accuracy", "(TP + TN) / Total", "Percentage of all test patients predicted correctly."),
            ("Precision", "TP / (TP + FP)", "Of patients predicted to have heart disease, how many actually have it."),
            ("Recall (Sensitivity)", "TP / (TP + FN)", "Of patients who actually have heart disease, how many the model correctly caught."),
            ("F1-Score", "2 × (Precision × Recall) / (Precision + Recall)", "Balanced combined score of Precision and Recall (used to choose the best model)."),
            ("Confusion Matrix", "[[TN, FP], [FN, TP]]", "Table showing True Negatives, False Positives, False Negatives, and True Positives."),
        ],
        columns=["Metric", "Simple Formula", "What It Means"],
    )
    st.dataframe(metric_explain, hide_index=True, width="stretch")

    render_disclaimer()


def main() -> None:
    """Application entrypoint and sidebar navigation router."""
    inject_custom_css()
    evaluation, dataset_summary, cleaned_df, models = load_artifacts()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = NAV_OPTIONS[0]

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>Heart Disease Predictor</h2>
                <p>ML Clinical Case Study &bull; UCI Dataset #45</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="nav_page",
            label_visibility="collapsed",
        )

        best_metrics = evaluation["best_model_metrics"]
        st.markdown(
            f"""
            <div class="sidebar-meta">
                <strong>Active Best Model</strong><br>
                {evaluation['best_model_name']}<br>
                <span style="color:#0F766E;font-weight:700;">
                    Acc: {best_metrics['accuracy']*100:.2f}% &bull; F1: {best_metrics['f1_score']*100:.2f}%
                </span>
                <hr style="margin:0.6rem 0;border:none;border-top:1px solid #E2E8F0;">
                <strong>Dataset:</strong> UCI Cleveland ({dataset_summary['cleaned_rows']} rows)<br>
                <strong>Features:</strong> 6 prescribed attributes<br>
                <strong>Models:</strong> 5 prescribed algorithms
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected_page == "Home Dashboard":
        render_home_dashboard(evaluation, dataset_summary, cleaned_df)
    elif selected_page == "Heart Disease Prediction":
        render_prediction_page(evaluation, cleaned_df, models)
    elif selected_page == "Model Comparison":
        render_model_comparison(evaluation)
    elif selected_page == "About the Project":
        render_about_page(dataset_summary, evaluation)


if __name__ == "__main__":
    main()
