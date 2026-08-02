"""
===========================================================
Tourism Package Prediction
Data Registration Script
Author : Kamal J
===========================================================
"""

import pandas as pd

# ----------------------------------------------------------
# Dataset Location
# ----------------------------------------------------------

DATA_PATH = "data/tourism.csv"

# ----------------------------------------------------------
# Expected Columns
# ----------------------------------------------------------

EXPECTED_COLUMNS = [
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

print("=" * 60)
print("Tourism Package Prediction")
print("Dataset Registration")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

# ----------------------------------------------------------
# Dataset Summary
# ----------------------------------------------------------

print(f"\nDataset Shape : {df.shape}")

print(f"Number of Rows    : {df.shape[0]}")
print(f"Number of Columns : {df.shape[1]}")

# ----------------------------------------------------------
# Validate Columns
# ----------------------------------------------------------

missing_columns = [
    column
    for column in EXPECTED_COLUMNS
    if column not in df.columns
]

if len(missing_columns) == 0:
    print("\nDataset validation successful.")
    print(f"All {len(EXPECTED_COLUMNS)} expected columns are present.")
else:
    print("\nDataset validation failed.")
    print("Missing Columns:")
    print(missing_columns)

# ----------------------------------------------------------
# Dataset Information
# ----------------------------------------------------------

print("\nColumn Data Types")
print("-" * 60)
print(df.dtypes)

# ----------------------------------------------------------
# Missing Values
# ----------------------------------------------------------

print("\nMissing Values")
print("-" * 60)
print(df.isnull().sum())

# ----------------------------------------------------------
# Sample Records
# ----------------------------------------------------------

print("\nFirst Five Records")
print("-" * 60)
print(df.head())

print("\nDataset registration completed successfully.")