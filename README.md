# Heart Disease Prediction System Using Machine Learning

## 1. Project Title
**Heart Disease Prediction System Using Machine Learning**

## 2. Project Introduction
This project is an end-to-end Machine Learning web application built for an academic case study. It uses the official **UCI Heart Disease Dataset** to predict whether a person is likely to have heart disease from six core clinical measurements, compares five prescribed classification algorithms fairly, and deploys the best-performing trained model in a clean Streamlit healthcare dashboard.

> **Academic Disclaimer:** This system is strictly an educational Machine Learning project. Its predictions are **not a medical diagnosis**. Always consult a qualified healthcare professional for medical evaluation.

## 3. Problem Statement
Develop a Machine Learning model to predict whether a person is likely to have heart disease using medical information such as:
1. Age
2. Gender
3. Cholesterol
4. Blood Pressure
5. Maximum Heart Rate
6. Chest Pain Type

The system preprocesses the dataset, selects relevant features, trains five prescribed classification algorithms, and compares them using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrix**.

## 4. Objectives
- Use only the official UCI Heart Disease Dataset (no Kaggle, synthetic, or external patient records).
- Select the exact six features prescribed in the problem statement.
- Convert the original diagnosis attribute (`num`) into a binary target (`0` = No Heart Disease, `1–4` → `1` = Heart Disease Present).
- Apply leak-free preprocessing using Scikit-learn `Pipeline` and `ColumnTransformer`.
- Train and evaluate strictly the five faculty-prescribed ML algorithms on the same stratified train/test split.
- Automatically select the best-performing model from actual test results and save all models using Joblib.
- Provide an interactive Streamlit dashboard for live predictions, model comparison, and easy CCA explanation.

## 5. Dataset Source
- **Official Source:** [UCI Machine Learning Repository — Heart Disease Dataset (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Archive URL:** `https://archive.ics.uci.edu/static/public/45/heart+disease.zip`
- **Selected File:** `processed.cleveland.data` (303 unique patient records, 14 attributes)

### Why `processed.cleveland.data` Was Selected
We inspected all four official processed files inside the UCI archive before training:

| File | Institution | Rows | Missing (14 cols) | Missing (6 cols) | Chol = 0 | BP = 0 | Duplicates | Selected |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `processed.cleveland.data` | Cleveland Clinic Foundation | 303 | 6 | 0 | 0 | 0 | 0 | Yes |
| `processed.hungarian.data` | Hungarian Institute of Cardiology | 294 | 782 | 25 | 0 | 0 | 1 | No |
| `processed.switzerland.data` | University Hospital, Zurich | 123 | 273 | 3 | 123 | 0 | 0 | No |
| `processed.va.data` | V.A. Medical Center, Long Beach | 200 | 698 | 116 | 49 | 1 | 1 | No |

`processed.cleveland.data` is the canonical UCI benchmark cited in `heart-disease.names` and has zero missing values in the six required features, zero impossible zero readings for cholesterol or blood pressure, and zero duplicate rows.

### Binary Target Mapping
- Original `num = 0`: **164 patients (54.1%)** → `target = 0` (**No Heart Disease**)
- Original `num = 1, 2, 3, 4` (55 + 36 + 35 + 13): **139 patients (45.9%)** → `target = 1` (**Heart Disease Present**)

## 6. Features Used
| UCI Column | Feature Name | Meaning / Values | Preprocessing Inside Pipeline |
|---|---|---|---|
| `age` | Age (years) | Patient age in years (29–77 in Cleveland) | `SimpleImputer(median)` + `StandardScaler` |
| `sex` | Gender | `0` = Female, `1` = Male | `SimpleImputer(most_frequent)` |
| `cp` | Chest Pain Type | `1`: Typical Angina, `2`: Atypical Angina, `3`: Non-Anginal Pain, `4`: Asymptomatic | `SimpleImputer(most_frequent)` + `OneHotEncoder` |
| `trestbps` | Resting Blood Pressure | Resting blood pressure in mm Hg (94–200) | `SimpleImputer(median)` + `StandardScaler` |
| `chol` | Cholesterol Level | Serum cholesterol in mg/dL (126–564) | `SimpleImputer(median)` + `StandardScaler` |
| `thalach` | Maximum Heart Rate | Max heart rate achieved in bpm (71–202) | `SimpleImputer(median)` + `StandardScaler` |

## 7. Five Machine Learning Algorithms
Strictly the five faculty-prescribed algorithms are implemented (no extra ML algorithms are used):
1. **Logistic Regression** (`LogisticRegression(max_iter=1000, random_state=42)`)
2. **K-Nearest Neighbors (KNN)** (`KNeighborsClassifier(n_neighbors=7)`)
3. **Decision Tree** (`DecisionTreeClassifier(max_depth=5, random_state=42)`)
4. **Support Vector Machine (SVM)** (`SVC(kernel="rbf", C=1.0, random_state=42)`)
5. **Random Forest** (`RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)`)

## 8. Technologies Used
- **Language:** Python 3.14
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Testing:** Python `unittest` & Streamlit `AppTest`

## 9. Project Structure
```text
heart_disease_prediction_system/
├── app.py                          # Main Streamlit web application (4 sections)
├── requirements.txt                # Python package dependencies
├── README.md                       # Project documentation
├── .streamlit/
│   └── config.toml                 # White, blue & teal Streamlit theme config
├── data/
│   ├── processed.cleveland.data    # Official UCI Cleveland processed dataset
│   ├── heart-disease.names         # Official UCI dataset documentation
│   ├── cleaned_heart_disease.csv   # Six selected features + binary target
│   └── raw/                        # Original downloaded UCI archive & extracted files
├── models/
│   ├── logistic_regression.joblib  # Saved Logistic Regression pipeline
│   ├── knn.joblib                  # Saved KNN pipeline
│   ├── decision_tree.joblib        # Saved Decision Tree pipeline
│   ├── svm.joblib                  # Saved SVM pipeline
│   ├── random_forest.joblib        # Saved Random Forest pipeline
│   ├── best_model.joblib           # Copy of best-performing pipeline (SVM)
│   ├── evaluation_results.json     # Actual test & CV metrics + confusion matrices
│   └── dataset_summary.json        # Dataset audit & comparison metadata
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, column names, labels, validation bounds
│   ├── data_loader.py              # UCI download, inspection, loading, target conversion
│   ├── preprocessing.py            # Stratified split, ColumnTransformer, validation
│   ├── train_models.py             # Trains & saves all five prescribed pipelines
│   └── evaluate_models.py          # Metrics, best-model selection, Matplotlib/Seaborn charts
└── tests/
    └── test_pipeline.py            # Automated pipeline, artifact, and UI tests
```

## 10. Installation Instructions
```powershell
python -m pip install -r requirements.txt
```

## 11. Execution Instructions
1. **(Optional) Re-run training and evaluation:**
   ```powershell
   python -m src.train_models
   ```
   *(If `data/processed.cleveland.data` is absent, it downloads the official UCI archive automatically.)*

2. **Start the Streamlit web application:**
   ```powershell
   python -m streamlit run app.py
   ```

3. Open the local URL shown in the terminal (default: `http://localhost:8501`).

4. **(Optional) Run automated verification tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

## 12. Model Evaluation Details
- **Split:** Stratified 80% Train (**242 patients**) / 20% Test (**61 patients**), `random_state=42`.
- **Zero Data Leakage:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are fitted strictly on `X_train` inside each algorithm's Scikit-learn `Pipeline`.
- **Selection Criterion:** Highest **F1-Score** on the held-out test set (tie-breakers: Accuracy, Recall, Precision).

### Actual Held-Out Test Set Results (61 Unseen Patients)
| Algorithm | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TN, FP, FN, TP) | 5-Fold Train CV F1 |
|---|---:|---:|---:|---:|---|---:|
| **Support Vector Machine (SVM)** *(Best)* | **86.89%** | **88.46%** | **82.14%** | **85.19%** | TN=30, FP=3, FN=5, TP=23 | 70.22% |
| Logistic Regression | 83.61% | 84.62% | 78.57% | 81.48% | TN=29, FP=4, FN=6, TP=22 | 74.20% |
| Random Forest | 81.97% | 81.48% | 78.57% | 80.00% | TN=28, FP=5, FN=6, TP=22 | 73.13% |
| K-Nearest Neighbors (KNN) | 80.33% | 75.00% | 85.71% | 80.00% | TN=25, FP=8, FN=4, TP=24 | 71.22% |
| Decision Tree | 75.41% | 74.07% | 71.43% | 72.73% | TN=26, FP=7, FN=8, TP=20 | 65.83% |

*Note: All numbers above are generated directly from `models/evaluation_results.json` after training on the official UCI Cleveland dataset. Because the test set has 61 patients (1 patient ≈ 1.64%), 5-fold stratified cross-validation F1 on the 242 training patients is also reported for transparency.*

## 13. Public Deployment (Streamlit Community Cloud)
To share this application publicly via a WhatsApp-friendly HTTPS link for computers, laptops, and mobile phones, see [DEPLOYMENT.md](DEPLOYMENT.md) for the step-by-step GitHub + Streamlit Community Cloud setup instructions.

Key cloud-readiness features included:
- `requirements.txt` and `.streamlit/config.toml` configured for Linux cloud deployment.
- Official UCI dataset (`data/processed.cleveland.data`) and all five trained Joblib models (`models/*.joblib`) included in the repository (~2.0 MB total).
- Automatic `scikit-learn` version mismatch fallback inside `app.py` that rebuilds the exact same five prescribed pipelines from `data/processed.cleveland.data` if the cloud container runs a different `scikit-learn` version.
- Responsive layout (`initial_sidebar_state="auto"` and mobile CSS media queries) tested for desktops, laptops, and smartphones.
