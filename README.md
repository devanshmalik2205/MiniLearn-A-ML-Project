<div align="center">

# MiniLearn

**An interactive, from-scratch Machine Learning studio built with pure NumPy and Flask.**

*Upload any CSV — inspect data health, explore patterns, train & tune syllabus ML models, evaluate with rigorous statistics, persist versioned artifacts, and explain predictions with zero black-box frameworks.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20API-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![NumPy](https://img.shields.io/badge/ML%20Engine-Pure%20NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SQLite](https://img.shields.io/badge/Model%20Hub-SQLite%20%2B%20HMAC--SHA256-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Supported Algorithms](#supported-algorithms)
- [Architecture & Project Structure](#architecture--project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Running the Test Suites](#running-the-test-suites)

---

## Overview

**MiniLearn** is a full-stack educational Machine Learning web application designed around a university AI/ML curriculum. Rather than wrapping `scikit-learn`, every supervised algorithm, cross-validation split, evaluation metric, and explainability routine is implemented directly in **NumPy** so the mechanics stay transparent and inspectable.

Drop in any CSV file (or use the bundled `static/titanic_sample.csv`) to go from raw tabular data to a saved, explainable, versioned model in minutes.

---

## Key Features

| Module | What It Does |
| :--- | :--- |
| **Smart CSV Ingestion & Data Health** | Auto-detects UTF-8 / Windows-1252 encodings and delimiters (`,`, `;`, `\t`, `\|`), profiles columns semantically & statistically, flags ID/date/leakage columns, and computes a dataset readiness score. |
| **Intelligent Task Recommender** | Two-stage recommendation engine that filters invalid targets (IDs, dates, high-cardinality text, leaky proxies) and validates candidate supervised & unsupervised tasks via 3-fold CV. |
| **Exploratory Data Analysis (EDA)** | Generates outlier boxplots, correlation heatmaps, and violin plots (Matplotlib/Seaborn), plus column comparisons, K-Means clustering ($k = 2\text{–}6$), anomaly detection, and PCA. |
| **Automated Training & Tuning** | Handles median imputation, low-cardinality one-hot encoding, z-score scaling, inner-CV hyperparameter tuning, repeated $k$-fold CV, and a locked 20% hold-out test set. |
| **Model Evaluation Centre** | Reports Accuracy, Macro Precision/Recall/F1, ROC-AUC & PR-AP curves, $R^2$, RMSE, MAE, paired bootstrap confidence intervals, statistical tie detection, weak-signal warnings, and learning curves. |
| **Model Hub & Persistence** | Saves versioned models (`v1`, `v2`, …) to SQLite + tamper-evident JSON artifacts verified with **HMAC-SHA256** (no unsafe `pickle`). Supports zero-retraining inference, side-by-side model comparison, and artifact downloads. |
| **Model Explainability Centre** | Held-out permutation importance (mean ± SD), standardized & unscaled linear/SVM coefficients, interactive Decision Tree structures in original feature units, Random Forest ensemble importance, Partial Dependence Plots (PDP), local explanations, counterfactual What-If analysis, and collinearity audits. |
| **Interactive Predictions** | Auto-generates input forms with sensible defaults (median/mode) to test predictions live across trained models or loaded Model Hub artifacts. |

---

## Supported Algorithms

All models are implemented from scratch in [`minilearn.py`](minilearn.py):

### Classification
- **Baseline** (most common class)
- **Logistic Regression** *(gradient descent on cross-entropy; tunes learning rate)*
- **Linear SVM** *(sub-gradient descent on hinge loss with L2 regularization; tunes `reg`)*
- **K-Nearest Neighbours (KNN)** *(tunes $k \in \{3, 5, 9, 15\}$)*
- **Gaussian Naive Bayes** *(Maximum Likelihood mean & variance)*
- **Decision Tree** *(Gini impurity splitting; tunes `max_depth`)*
- **Random Forest** *(bootstrapped bagged trees with random feature subsets; tunes `max_depth`)*

### Regression
- **Baseline** (mean target value)
- **Linear Regression** *(Ordinary Least Squares)*
- **Ridge Regression** *(L2-regularized closed-form; tunes $\alpha \in \{0.1, 1, 10, 100\}$)*
- **KNN Regressor** *(tunes $k \in \{3, 5, 9, 15\}$)*
- **Decision Tree Regressor** *(variance reduction splitting; tunes `max_depth`)*
- **Random Forest Regressor** *(averaged bagged regression trees; tunes `max_depth`)*

### Unsupervised Exploration
- **K-Means Clustering**, **Anomaly Detection**, and **Principal Component Analysis (PCA)** in [`explore.py`](explore.py).

---

## Architecture & Project Structure

```mermaid
flowchart LR
    UI["Web UI<br/>(static/index.html)"] --> API["Flask Backend<br/>(app.py)"]
    API --> Health["Data Health &<br/>Recommendations<br/>(health.py)"]
    API --> Explore["EDA, Clustering,<br/>PCA & Anomalies<br/>(explore.py)"]
    API --> Core["NumPy ML Engine<br/>(minilearn.py)"]
    Core --> Eval["Evaluation Centre<br/>(evaluation.py)"]
    API --> Predict["Live Predictions<br/>(predict.py)"]
    API --> Hub["Model Hub<br/>(model_hub.py)"]
    API --> XAI["Explainability Centre<br/>(explainability.py)"]
    Hub --> Storage[("SQLite Metadata +<br/>HMAC-Signed JSON Artifacts<br/>(saved_models/)")]
    XAI --> Hub
```

```text
MiniLearn-A-ML-Project/
├── app.py                        # Flask web server & REST API layer
├── minilearn.py                  # Pure NumPy ML models, preprocessing, CV & tuning
├── health.py                     # Column profiling, data health checks & task recommender
├── explore.py                    # Seaborn/Matplotlib EDA plots, K-Means, PCA & anomalies
├── evaluation.py                 # ROC/PR curves, bootstrap CIs, learning curves & diagnostics
├── predict.py                    # Dynamic prediction form spec & single-row inference
├── model_hub.py                  # SQLite registry & HMAC-SHA256 JSON artifact persistence
├── explainability.py             # Global/local XAI, PDP, tree inspection & What-If analysis
├── requirements.txt              # Python dependencies
├── static/
│   ├── index.html                # Single-page interactive frontend
│   └── titanic_sample.csv        # Sample dataset included for quick testing
├── saved_models/                 # Persisted model_hub.db & *.artifact.json files
├── test_recommendations.py       # 12-scenario task recommendation test suite
├── test_evaluation_centre.py     # 10-scenario model evaluation test suite
├── test_model_hub.py             # End-to-end persistence, versioning & integrity tests
└── test_explainability.py        # 11-requirement explainability verification suite
```

---

## Getting Started

### Prerequisites

- **Python 3.9+**
- `pip`

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/devanshmalik2205/MiniLearn-A-ML-Project.git
   cd MiniLearn-A-ML-Project
   ```

2. **Create and activate a virtual environment** *(recommended)*
   ```bash
   python -m venv .venv
   ```
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open in your browser**
   Visit [http://127.0.0.1:5000](http://127.0.0.1:5000) and upload any CSV (or try `static/titanic_sample.csv`).

> **Note:** Uploads up to **25 MB** are supported. Datasets with more than **2,000 rows** are automatically sampled during training to keep model ranking responsive.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web interface (`static/index.html`). |
| `GET` | `/api/current_dataset` | Returns the most recently uploaded CSV metadata and contents. |
| `POST` | `/api/analyze` | Profiles a CSV and checks data health (without `target`), or trains, tunes, and ranks models (with `target`). |
| `POST` | `/api/explore` | Runs unsupervised analysis (`mode`: `overview`, `compare`, `groups`, `anomalies`, `pca`). |
| `POST` | `/api/predict` | Runs single-row inference across trained models for a given dataset and target. |
| `GET` | `/api/models` | Lists all saved models in the Model Hub. |
| `POST` | `/api/models/save` | Trains and persists a versioned model + preprocessing pipeline to the Model Hub. |
| `GET` | `/api/models/<model_id>` | Retrieves full metadata and evaluation metrics for a saved model. |
| `POST` | `/api/models/<model_id>/load` | Loads a saved model artifact and preprocessing spec without retraining. |
| `POST` | `/api/models/<model_id>/predict` | Generates zero-retraining predictions from a saved model. |
| `POST` | `/api/models/compare` | Compares multiple saved models side by side. |
| `GET` | `/api/models/<model_id>/download` | Downloads the model artifact or metadata JSON (`?kind=artifact\|metadata`). |
| `DELETE` | `/api/models/<model_id>` | Deletes a specific saved model version. |
| `GET` | `/api/models/<model_id>/explain` | Returns global feature importance, intrinsic model explanations, and reliability audit. |
| `POST` | `/api/models/<model_id>/explain/local` | Explains an individual prediction with feature contributions / decision path. |
| `POST` | `/api/models/<model_id>/explain/pdp` | Computes Partial Dependence Plot (PDP) data for a selected feature. |
| `POST` | `/api/models/<model_id>/explain/whatif` | Runs counterfactual What-If analysis using the saved model without retraining. |

---

## Running the Test Suites

Each core subsystem includes a standalone verification script:

```bash
python test_recommendations.py
python test_evaluation_centre.py
python test_model_hub.py
python test_explainability.py
```

> **Note:** `test_model_hub.py` and `test_explainability.py` reset and repopulate `saved_models/` during execution to guarantee deterministic test runs.
