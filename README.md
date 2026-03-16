<div align="center">

# 💳 Credit Card Fraud Detection

### MLOps Term Project — End-to-End Fraud Detection Pipeline

*Data Preprocessing · Model Training · Experiment Tracking · Model Registry · Performance Monitoring*

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![MLflow](https://img.shields.io/badge/Tracking-MLflow%202.22-0194E2?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Model-Logistic%20Regression-F7931E?style=flat-square)
![Colab](https://img.shields.io/badge/Environment-Google%20Colab-F9AB00?style=flat-square&logo=google-colab)

</div>

---

## 🧠 Project Overview

An end-to-end **MLOps pipeline** for detecting credit card fraud, built as a Jupyter notebook. The project covers the full ML lifecycle — from data preprocessing and model training to experiment tracking, artifact logging, model registration, and performance monitoring — all managed with **MLflow**.

The dataset used is the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle, a highly imbalanced dataset of real anonymized credit card transactions.

---

## 📋 Pipeline Steps

### 1. 📦 Setup & Installation
Installs all required dependencies: `pandas`, `scikit-learn`, and `mlflow==2.22.0`.

### 2. 🔧 Data Loading & Preprocessing
- Loads `creditcard.csv`
- Scales the `Amount` and `Time` features using **StandardScaler**
- Drops the original unscaled columns
- Separates features (`X`) from the fraud label (`y` — Class 0/1)
- Splits into **70% training / 30% test** sets with stratification to preserve class balance

### 3. 🏋️ Model Training
Trains a **Logistic Regression** model with:
- Solver: `liblinear`
- `class_weight='balanced'` — handles the severe class imbalance (fraud is rare)
- Random state: `42` for reproducibility

### 4. 📊 Evaluation Metrics
The model is evaluated with fraud-focused metrics (accuracy alone is misleading on imbalanced data):

| Metric | Description |
|---|---|
| **AUPRC** | Area Under Precision-Recall Curve — primary metric for fraud detection |
| **Precision (Fraud)** | Of flagged transactions, how many are actually fraud |
| **Recall (Fraud)** | Of actual fraud cases, how many were caught |
| **F1-Score (Fraud)** | Harmonic mean of precision and recall |
| **Accuracy** | Overall classification accuracy |

### 5. 📝 MLflow Experiment Tracking
Every run is logged to MLflow with:
- **Parameters** — model type, solver, random state
- **Metrics** — AUPRC, precision, recall, F1, accuracy
- **Artifacts** — confusion matrix and classification report saved as `.txt` files
- **Model artifact** — the trained model saved and versioned

### 6. 🗂️ Model Registry
The trained model is registered in the **MLflow Model Registry** under:
```
CreditCardFraudModel_Alezz_Colab
```
Model versions can be promoted through stages (Staging → Production) via the MLflow UI.

### 7. 📡 Performance Monitoring
The pipeline logs key metrics on each run, enabling monitoring of model drift over time. New data runs can be compared against baseline runs directly in the MLflow UI.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML Framework | scikit-learn |
| Experiment Tracking | MLflow 2.22 |
| Data Processing | Pandas · NumPy |
| Environment | Google Colab / Jupyter |

---

## 🚀 Getting Started

### Option 1 — Google Colab (Recommended)

1. Open the notebook in Google Colab
2. Upload `creditcard.csv` when prompted
3. Run all cells in order

```python
# The notebook will prompt you to upload the dataset
from google.colab import files
uploaded = files.upload()
```

### Option 2 — Local Jupyter

```bash
# 1. Clone the repository
git clone https://github.com/Aalezz/Term-project.git
cd Term-project

# 2. Install dependencies
pip install pandas scikit-learn mlflow==2.22.0

# 3. Place creditcard.csv in the project root

# 4. Launch Jupyter
jupyter notebook Term_Project_Alezz_Aldumaini.ipynb
```

### Dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root before running.

---

## 📈 Viewing the MLflow UI

After running the notebook, an `mlruns/` folder is created locally. To explore experiments visually:

```bash
# Download mlruns from Colab (run inside notebook)
!zip -r mlruns.zip mlruns
files.download('mlruns.zip')

# Then locally, navigate to the folder containing mlruns/ and run:
mlflow ui
```

Open [http://localhost:5000](http://localhost:5000) to explore all runs, metrics, artifacts, and registered models.

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">
  Built with ❤️ using <a href="https://mlflow.org">MLflow</a> · <a href="https://scikit-learn.org">scikit-learn</a> · <a href="https://colab.research.google.com">Google Colab</a>
  <br><br>
  <i>MLOps Term Project — Alezz Aldumaini (ID: 2101370)</i>
</div>
