"""Central configuration for the Heart Disease Prediction System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = RAW_DIR / "extracted"
MODELS_DIR = PROJECT_ROOT / "models"

UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/45/heart+disease"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_ARCHIVE_PATH = RAW_DIR / "heart_disease.zip"
RAW_DATASET_PATH = DATA_DIR / "processed.cleveland.data"
NAMES_FILE_PATH = DATA_DIR / "heart-disease.names"
CLEANED_DATASET_PATH = DATA_DIR / "cleaned_heart_disease.csv"

EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
DATASET_SUMMARY_PATH = MODELS_DIR / "dataset_summary.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Official 14 attributes of processed.cleveland.data from heart-disease.names
RAW_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

# Six features prescribed in the problem statement
SELECTED_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "thalach"]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach"]
BINARY_FEATURES = ["sex"]
CATEGORICAL_FEATURES = ["cp"]
TARGET_COLUMN = "target"

FEATURE_DISPLAY_NAMES = {
    "age": "Age (years)",
    "sex": "Gender",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "thalach": "Maximum Heart Rate (bpm)",
}

SEX_LABELS = {
    0: "Female",
    1: "Male",
}

CP_LABELS = {
    1: "Typical Angina",
    2: "Atypical Angina",
    3: "Non-Anginal Pain",
    4: "Asymptomatic",
}

# Realistic medical validation ranges covering the entire UCI Cleveland dataset
INPUT_RANGES = {
    "age": (18, 100),
    "trestbps": (70, 250),
    "chol": (100, 600),
    "thalach": (60, 230),
}

# Strictly the five prescribed ML algorithms
MODEL_SLUGS = {
    "Logistic Regression": "logistic_regression",
    "K-Nearest Neighbors (KNN)": "knn",
    "Decision Tree": "decision_tree",
    "Support Vector Machine (SVM)": "svm",
    "Random Forest": "random_forest",
}

ALGORITHM_DESCRIPTIONS = {
    "Logistic Regression": (
        "A linear classification algorithm that estimates the probability of heart disease "
        "by combining patient features into a weighted score and passing it through a sigmoid function."
    ),
    "K-Nearest Neighbors (KNN)": (
        "A distance-based algorithm that looks at the K closest training patients in scaled feature space "
        "and predicts the majority class among those neighbors."
    ),
    "Decision Tree": (
        "A rule-based model that splits patient data step by step using simple threshold questions "
        "(such as chest pain type, age, or maximum heart rate) to reach a classification."
    ),
    "Support Vector Machine (SVM)": (
        "A margin-based classifier that finds the best separating boundary between patients with "
        "and without heart disease using a kernel function to capture non-linear patterns."
    ),
    "Random Forest": (
        "An ensemble of many decision trees trained on random subsets of the training data and features. "
        "It combines their votes to produce a more stable and accurate prediction."
    ),
}
