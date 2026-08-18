"""
Streamlit app for ML Assignment 2.
Dataset: Breast Cancer Wisconsin (Diagnostic), UCI ML Repository.
Models: Logistic Regression, Decision Tree, kNN, Naive Bayes, Random Forest.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(page_title="ML Assignment 2 - Classifier Demo", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest_ensemble.pkl",
}

FEATURE_COLUMNS = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
    "mean fractal dimension", "radius error", "texture error", "perimeter error",
    "area error", "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area",
    "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension",
]
TARGET_COL = "target"
CLASS_NAMES = ["malignant", "benign"]


@st.cache_resource
def load_scaler():
    with open(MODEL_DIR / "scaler.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_model(filename: str):
    with open(MODEL_DIR / filename, "rb") as f:
        return pickle.load(f)


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


st.title("🩺 Breast Cancer Classification — Model Demo")
st.caption(
    "ML Assignment 2 · Dataset: Breast Cancer Wisconsin (Diagnostic), UCI ML Repository"
)

st.sidebar.header("1. Upload test data")
uploaded_file = st.sidebar.file_uploader(
    "Upload test_data.csv (features + optional 'target' column)", type=["csv"]
)

st.sidebar.header("2. Choose a model")
selected_model_name = st.sidebar.selectbox("Model", list(MODEL_FILES.keys()))

st.sidebar.markdown("---")
st.sidebar.info(
    "Use the `test_data.csv` provided in this repository, or upload your own "
    "CSV with the same 30 feature columns from the Breast Cancer Wisconsin "
    "dataset. Include a `target` column (0 = malignant, 1 = benign) to see "
    "evaluation metrics."
)

if uploaded_file is None:
    st.info("👈 Upload a test CSV file from the sidebar to get started.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the uploaded CSV: {e}")
    st.stop()

missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
if missing_cols:
    st.error(
        f"Uploaded CSV is missing {len(missing_cols)} required feature column(s), "
        f"e.g. {missing_cols[:5]}. Please upload data with all 30 original "
        "Breast Cancer Wisconsin feature columns."
    )
    st.stop()

has_labels = TARGET_COL in df.columns

st.subheader("Preview of uploaded data")
st.dataframe(df.head(10), use_container_width=True)
st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")

X = df[FEATURE_COLUMNS]
scaler = load_scaler()
X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLUMNS, index=X.index)

model = load_model(MODEL_FILES[selected_model_name])
y_pred = model.predict(X_scaled)
y_proba = model.predict_proba(X_scaled)[:, 1]

st.subheader(f"Predictions — {selected_model_name}")
pred_df = df.copy()
pred_df["predicted_class"] = [CLASS_NAMES[p] for p in y_pred]
pred_df["probability_benign"] = np.round(y_proba, 4)
st.dataframe(pred_df.head(20), use_container_width=True)

if has_labels:
    y_true = df[TARGET_COL]
    metrics = compute_metrics(y_true, y_pred, y_proba)

    st.subheader("Evaluation metrics")
    cols = st.columns(6)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.4f}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Confusion matrix**")
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.markdown("**Classification report**")
        report = classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
else:
    st.warning(
        "No 'target' column found in the uploaded CSV — showing predictions only. "
        "Include a 'target' column to see accuracy/AUC/precision/recall/F1/MCC, "
        "the confusion matrix, and the classification report."
    )

if has_labels:
    st.subheader("Compare all models on this test data")
    if st.button("Run all 5 models"):
        rows = []
        for name, fname in MODEL_FILES.items():
            m = load_model(fname)
            yp = m.predict(X_scaled)
            ypr = m.predict_proba(X_scaled)[:, 1]
            row = {"Model": name}
            row.update(compute_metrics(y_true, yp, ypr))
            rows.append(row)
        comp_df = pd.DataFrame(rows).round(4)
        st.dataframe(comp_df, use_container_width=True)
