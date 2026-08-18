# ML Assignment 2 — Breast Cancer Classification

**Course:** Machine Learning · M.Tech (AIML/DSE) · BITS Pilani WILP
**Submission:** GitHub repo + live Streamlit app + BITS Virtual Lab screenshot

---

## a. Problem Statement

Breast cancer diagnosis relies on interpreting characteristics of cell nuclei
extracted from a digitized image of a fine needle aspirate (FNA) of a breast
mass. The goal of this project is to build and compare multiple machine
learning classifiers that predict whether a breast mass is **malignant** or
**benign** based on these measured characteristics, and to expose the trained
models through an interactive Streamlit web application for evaluation.

This is a **binary classification** problem.

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository (also bundled with
  `scikit-learn` as `load_breast_cancer`, which mirrors the original UCI data)
- **Instances:** 569 (≥ 500 required ✅)
- **Features:** 30 numeric features (≥ 12 required ✅) — computed from digitized
  images of cell nuclei, in three groups of 10 base measurements each reported
  as *mean*, *standard error*, and *worst* value:
  - radius, texture, perimeter, area, smoothness, compactness, concavity,
    concave points, symmetry, fractal dimension
- **Target:** binary — `0 = malignant`, `1 = benign`
  - Class balance: 212 malignant / 357 benign
- **Train/test split:** 80% / 20%, stratified by class, `random_state=42`
- **Preprocessing:** features standardized with `StandardScaler` (fit on the
  training split only, then applied to the test split and to any data
  uploaded to the Streamlit app)
- **`test_data.csv`** in this repo is the exact 20% held-out test split (114
  rows, features + true `target` label) used to compute all metrics below and
  intended for upload into the Streamlit app.

## c. GitHub Repository Link

[https://github.com/Thillai22/ml_assgmt](https://github.com/Thillai22/ml_assgmt)

## d. Models Used

All 5 models were trained on the same 80% training split and evaluated on the
same 20% held-out test split (`test_data.csv`).

> **Note on model count:** the assignment brief lists 5 named models
> (Logistic Regression, Decision Tree, kNN, Naive Bayes, Random Forest) but
> refers to "all 6 ML models" in one sentence — this appears to be a wording
> inconsistency in the brief. All 5 listed models are implemented below.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9561 | 0.9932 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

*(Regenerate these numbers any time by running `python model/train_models.py` —
they are written to `metrics_summary.csv`.)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best overall performer on this dataset (Accuracy 0.9825, MCC 0.9623). The classes are close to linearly separable once features are standardized, which suits a linear decision boundary well, and the model made only 2 misclassifications out of 114 test samples. |
| Decision Tree | Weakest of the five models (Accuracy 0.9123, MCC 0.8174). A single unpruned tree overfits the training data and is more sensitive to small variations in feature values, which shows up as more false negatives (missed malignant cases) than any other model. |
| kNN | Strong performance (Accuracy 0.9561, F1 0.9655), benefiting directly from feature standardization since it is a distance-based method. Slightly behind the ensemble/linear models on AUC. |
| Naive Bayes | Solid but not top-tier (Accuracy 0.9298). Its assumption of feature independence is a simplification that doesn't fully hold here (many of the 30 features are correlated, e.g. mean radius and mean area), which caps its precision/recall relative to the other models — though its AUC (0.9868) is still very high, showing it ranks/orders predictions well even when the default 0.5 threshold isn't optimal. |
| Random Forest (Ensemble) | Matches kNN on Accuracy/F1/Recall (0.9561/0.9655/0.9722) and posts the second-highest AUC (0.9932) after Logistic Regression. As expected, averaging many decision trees fixes the overfitting problem seen in the single Decision Tree, turning the weakest model's family into one of the strongest. |
| **Overall Winner for your dataset?** | **Logistic Regression** — highest score on 5 of 6 metrics (Accuracy, Precision, Recall, F1, MCC) and effectively tied for AUC. Random Forest is the strongest alternative if a non-linear/ensemble method is preferred, since it edges out Logistic Regression's robustness on unseen, noisier data despite the slightly lower headline scores here. |

## Repository Structure

```
project-folder/
│-- app.py                  # Streamlit application
│-- requirements.txt
│-- README.md
│-- test_data.csv           # held-out test split used for evaluation
│-- metrics_summary.csv     # metrics computed for the table above
│-- model/
│   │-- train_models.py     # trains all 5 models, computes metrics, saves .pkl files
│   │-- scaler.pkl
│   │-- logistic_regression.pkl
│   │-- decision_tree.pkl
│   │-- knn.pkl
│   │-- naive_bayes.pkl
│   │-- random_forest_ensemble.pkl
```

## Running Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # optional: retrains models & regenerates test_data.csv
streamlit run app.py
```

## Streamlit App Features

1. **CSV upload** — upload `test_data.csv` (or any CSV with the same 30
   feature columns, optionally with a `target` column).
2. **Model selection dropdown** — choose between all 5 trained models.
3. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC
   (shown when the uploaded CSV includes the `target` column).
4. **Confusion matrix & classification report** — rendered for the selected
   model, plus an optional "Run all 5 models" comparison table.

## Live App

> **TODO:** paste your deployed Streamlit Community Cloud URL here once you've
> completed the deploy step, e.g. `https://<your-app-name>.streamlit.app`
