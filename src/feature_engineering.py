"""
feature_engineering.py
-----------------------
Feature engineering + encoding/scaling pipeline for the Student
Performance dataset. Produces a fitted ColumnTransformer that can be
reused identically at training and inference time (saved as encoder.pkl
+ scaler.pkl via the pipeline object itself).
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_preprocessing import NUMERIC_COLS, CATEGORICAL_COLS


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional derived features that help model performance."""
    df = df.copy()

    # Study efficiency: hours studied relative to attendance
    df["Study_Efficiency"] = df["Hours_Studied"] / (df["Attendance"] + 1)

    # Overall support index: tutoring + parental education (numeric encoded on the fly)
    parent_edu_map = {"None": 0, "High School": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
    df["Parental_Education_Score"] = df["Parental_Education"].map(parent_edu_map).fillna(0)
    df["Support_Index"] = df["Tutoring_Sessions"] + df["Parental_Education_Score"]

    # Sleep deviation from the ideal 8 hours
    df["Sleep_Deviation"] = (df["Sleep_Hours"] - 8).abs()

    return df


ENGINEERED_NUMERIC_COLS = NUMERIC_COLS + [
    "Study_Efficiency",
    "Parental_Education_Score",
    "Support_Index",
    "Sleep_Deviation",
]


def build_preprocessor() -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - Scales numeric features with StandardScaler
      - One-hot encodes categorical features
    This single object acts as both the 'scaler' and 'encoder' referenced
    in the project structure; it is saved to artifacts/ as one fitted
    object (scaler.pkl) plus a copy of the fitted OneHotEncoder alone
    (encoder.pkl) for inspection/reuse.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return preprocessor
