"""
===========================================================
Tourism Package Prediction
Model Training Script
Author : Kamal J
===========================================================
"""

import os
import json
import joblib
import warnings
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# Create Models Folder
# ----------------------------------------------------------

os.makedirs("models", exist_ok=True)

# ----------------------------------------------------------
# Load Training Dataset
# ----------------------------------------------------------

print("=" * 60)
print("Tourism Package Prediction")
print("Model Training")
print("=" * 60)

train_df = pd.read_csv("artifacts/train.csv")
test_df = pd.read_csv("artifacts/test.csv")

print("\nTraining Dataset :", train_df.shape)
print("Testing Dataset  :", test_df.shape)

# ----------------------------------------------------------
# Split Features and Target
# ----------------------------------------------------------

X_train = train_df.drop("ProdTaken", axis=1)
y_train = train_df["ProdTaken"]

X_test = test_df.drop("ProdTaken", axis=1)
y_test = test_df["ProdTaken"]

# ----------------------------------------------------------
# Base Model
# ----------------------------------------------------------

rf = RandomForestClassifier(random_state=42)

# ----------------------------------------------------------
# Hyperparameter Grid
# ----------------------------------------------------------

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# ----------------------------------------------------------
# Grid Search
# ----------------------------------------------------------

print("\nPerforming Hyperparameter Tuning...")

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters")
print(grid_search.best_params_)

print(f"\nBest Cross Validation Accuracy : {grid_search.best_score_:.4f}")

# ----------------------------------------------------------
# Predictions
# ----------------------------------------------------------

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# ----------------------------------------------------------
# Evaluation
# ----------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation")
print("-" * 40)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

# ----------------------------------------------------------
# Save Model
# ----------------------------------------------------------

joblib.dump(best_model, "models/best_model.pkl")

print("\nModel saved successfully.")

# ----------------------------------------------------------
# Save Model Information
# ----------------------------------------------------------

model_info = {
    "Model": "Random Forest",
    "Best Parameters": grid_search.best_params_,
    "Cross Validation Accuracy": round(grid_search.best_score_, 4),
    "Test Accuracy": round(accuracy, 4),
    "Precision": round(precision, 4),
    "Recall": round(recall, 4),
    "F1 Score": round(f1, 4),
    "ROC AUC": round(roc_auc, 4)
}

with open("models/model_info.json", "w") as file:
    json.dump(model_info, file, indent=4)

print("Model information saved successfully.")

print("\nModel Training Completed Successfully.")