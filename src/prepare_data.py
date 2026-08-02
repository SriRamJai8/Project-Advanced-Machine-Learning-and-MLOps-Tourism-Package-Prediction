"""
===========================================================
Tourism Package Prediction
Data Preparation Script
Author : Kamal J
===========================================================
"""

import os
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ----------------------------------------------------------
# Ignore Warnings
# ----------------------------------------------------------

warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# Create Artifacts Folder
# ----------------------------------------------------------

os.makedirs("artifacts", exist_ok=True)

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

print("=" * 60)
print("Tourism Package Prediction")
print("Data Preparation")
print("=" * 60)

df = pd.read_csv("data/tourism.csv")

print(f"\nOriginal Dataset Shape : {df.shape}")

# ----------------------------------------------------------
# Remove Unnecessary Columns
# ----------------------------------------------------------

columns_to_remove = [
    "Unnamed: 0",
    "CustomerID"
]

df.drop(columns=columns_to_remove, inplace=True)

print(f"Dataset Shape after removing unnecessary columns : {df.shape}")

# ----------------------------------------------------------
# Clean Gender Column
# ----------------------------------------------------------

print("\nCleaning Gender column...")

df["Gender"] = df["Gender"].replace("Fe Male", "Female")

print("Gender column cleaned successfully.")

# ----------------------------------------------------------
# Encode Categorical Variables
# ----------------------------------------------------------

print("\nEncoding categorical variables...")

# Compatible with both older and newer Pandas versions
categorical_columns = df.select_dtypes(
    include=["object", "string"]
).columns

encoders = {}

for column in categorical_columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])
    encoders[column] = encoder

print("Categorical encoding completed successfully.")

# ----------------------------------------------------------
# Split Features and Target
# ----------------------------------------------------------

X = df.drop("ProdTaken", axis=1)
y = df["ProdTaken"]

print("\nFeature Matrix Shape :", X.shape)
print("Target Variable Shape :", y.shape)

# ----------------------------------------------------------
# Train-Test Split
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Feature Set :", X_train.shape)
print("Testing Feature Set  :", X_test.shape)
print("Training Target Set  :", y_train.shape)
print("Testing Target Set   :", y_test.shape)

# ----------------------------------------------------------
# Save Training and Testing Datasets
# ----------------------------------------------------------

train_df = X_train.copy()
train_df["ProdTaken"] = y_train

test_df = X_test.copy()
test_df["ProdTaken"] = y_test

train_df.to_csv("artifacts/train.csv", index=False)
test_df.to_csv("artifacts/test.csv", index=False)

print("\nTraining dataset saved successfully.")
print("Testing dataset saved successfully.")

print("\nFiles Created")
print("-" * 40)
print("artifacts/train.csv")
print("artifacts/test.csv")

print("\nData Preparation Completed Successfully.")