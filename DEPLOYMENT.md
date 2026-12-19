# Public Deployment Guide — Streamlit Community Cloud

This project is pre-configured for **free public HTTPS hosting** on **Streamlit Community Cloud**, so you can share one link with classmates and faculty on WhatsApp and they can open it on computers, laptops, or mobile phones without installing Python.

---

## Step 1: Create an Empty Public GitHub Repository

1. Open [https://github.com/new](https://github.com/new) and sign in to your GitHub account.
2. Enter a repository name, for example:
   ```text
   heart-disease-prediction-system
   ```
3. Choose **Public** (required for free open sharing on Streamlit Community Cloud).
4. **Do NOT** check "Add a README file", "Add .gitignore", or "Choose a license" (this project already includes them).
5. Click **Create repository**.
6. Copy the HTTPS repository URL shown on GitHub, e.g.:
   ```text
   https://github.com/<your-username>/heart-disease-prediction-system.git
   ```

---

## Step 2: Push This Local Project to GitHub

This folder is already initialized as a standalone Git repository on branch `main` with all required files committed (`app.py`, `src/`, `data/`, `models/`, `.streamlit/config.toml`, `requirements.txt`, `README.md`, and `.gitignore`).

Run these two commands inside `c:\Users\karth\Downloads\heart_disease_prediction_system`:

```powershell
git remote add origin https://github.com/<your-username>/heart-disease-prediction-system.git
git push -u origin main
```

Git Credential Manager will open a secure browser sign-in prompt if you are not yet signed in to GitHub.

---

## Step 3: Deploy on Streamlit Community Cloud

1. Open [https://share.streamlit.io/](https://share.streamlit.io/) and click **Continue with GitHub**.
2. Authorize Streamlit Community Cloud to access your GitHub repositories when prompted.
3. Click **Create app** (or **New app**).
4. Select:
   - **Repository:** `<your-username>/heart-disease-prediction-system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** e.g. `heart-disease-prediction-cca`
5. Click **Advanced settings...** and select **Python 3.12** (recommended for fast, prebuilt Linux wheels) or **Python 3.13**.
   *(Streamlit Community Cloud does not read `runtime.txt`; Python version is chosen in Advanced settings during initial deployment.)*
6. Click **Deploy!**.

Wait ~1–3 minutes while Streamlit installs `requirements.txt` and starts the app. You will get a public HTTPS URL like:

```text
https://<your-app-name>.streamlit.app
```

---

## Step 4: Verify Before Sharing on WhatsApp

Open the generated `https://...streamlit.app` link on both a **laptop** and a **phone** and check:
1. **Home Dashboard** loads cleanly (303 records, 6 features, 5 models, best accuracy metric).
2. **Heart Disease Prediction** works: click **Load UCI Positive Example** → **PREDICT HEART DISEASE** → confirms `Heart Disease Likely Present`, then try the Negative Example → confirms `Heart Disease Not Detected`.
3. **Model Comparison** shows the table, accuracy chart, precision/recall/F1 chart, and all 5 confusion matrices.
4. **About the Project** displays the UCI comparison table, features, algorithms, and evaluation metrics.

> **Cloud Version Compatibility Safeguard:** `app.py` automatically detects if the cloud container runs a different `scikit-learn` version than the locally saved `.joblib` files (catching `InconsistentVersionWarning` or unpickle errors) and safely rebuilds the exact same five prescribed pipelines from the committed official `data/processed.cleveland.data` file once on startup.

> **Sharing Note:** Free Streamlit Community Cloud apps go to sleep after a period of inactivity and show a single **"Yes, get this app back up!"** wake-up button if someone visits after idle time. Clicking it wakes the app in ~15–30 seconds.
