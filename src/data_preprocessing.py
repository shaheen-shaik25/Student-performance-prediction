"""
data_preprocessing.py
----------------------
Cleaning and preprocessing utilities for the Student Performance dataset.
"""

import pandas as pd
import numpy as np

NUMERIC_COLS = [
    "Age",
    "Study_Time",
    "Hours_Studied",
    "Attendance",
    "Previous_Grades",
    "Sleep_Hours",
    "Tutoring_Sessions",
]

CATEGORICAL_COLS = [
    "Gender",
    "Parental_Education",
    "Internet_Access",
    "Extra_Activities",
    "Family_Income",
    "Motivation_Level",
]

TARGET_COL = "Final_Score"


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset:
      - Drop exact duplicate rows
      - Impute missing numeric values with the median
      - Impute missing categorical values with the mode
      - Clip obviously invalid values into valid ranges
    """
    df = df.copy()

    # Drop duplicates
    df = df.drop_duplicates()

    # Impute numeric columns with median
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Impute categorical columns with mode
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # Sanity clipping
    if "Attendance" in df.columns:
        df["Attendance"] = df["Attendance"].clip(0, 100)
    if "Previous_Grades" in df.columns:
        df["Previous_Grades"] = df["Previous_Grades"].clip(0, 100)
    if "Sleep_Hours" in df.columns:
        df["Sleep_Hours"] = df["Sleep_Hours"].clip(0, 14)
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].clip(0, 100)

    df = df.reset_index(drop=True)
    return df


def get_feature_target_split(df: pd.DataFrame, target_col: str = TARGET_COL):
    """Split a cleaned DataFrame into X (features) and y (target)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
