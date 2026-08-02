"""
===========================================================
Tourism Package Prediction
Model Evaluation Script
Author : Kamal J
===========================================================
"""

import warnings
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

print("=" * 60)
print("Tourism Package Prediction")
print("Model Evaluation")
print("=" * 60)

# ----------------------------------------------------------
# Load Test Dataset
# ----------------------------------------------------------

test_df = pd.read_csv("artifacts/test.csv")

X_test = test_df.drop("ProdTaken", axis=1)
y_test = test_df["ProdTaken"]

# ----------------------------------------------------------
# Load Saved Model
# ----------------------------------------------------------

model = joblib.load("models/best_model.pkl")

print("\nSaved model loaded successfully.")

# ----------------------------------------------------------
# Predictions
# ----------------------------------------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ----------------------------------------------------------
# Evaluation Metrics
# ----------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation Metrics")
print("-" * 40)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

print("\nClassification Report")
print("-" * 40)
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print("-" * 40)
print(confusion_matrix(y_test, y_pred))

print("\nModel Evaluation Completed Successfully.")