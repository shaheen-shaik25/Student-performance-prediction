"""
predict.py
----------
Loads the trained pipeline (model.pkl, which already includes the fitted
preprocessor) and exposes a simple function to predict Final_Score for
new student records.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import pandas as pd
from feature_engineering import add_engineered_features
from utils import load_artifact


def predict_score(input_dict: dict) -> float:
    """
    Predict a student's final score from a dictionary of raw feature values.

    Expected keys:
        Gender, Age, Study_Time, Hours_Studied, Attendance, Previous_Grades,
        Parental_Education, Internet_Access, Extra_Activities, Sleep_Hours,
        Tutoring_Sessions, Family_Income, Motivation_Level
    """
    model = load_artifact("model.pkl")  # full pipeline: preprocessor + model

    df = pd.DataFrame([input_dict])
    df = add_engineered_features(df)

    prediction = model.predict(df)[0]
    prediction = float(max(0, min(100, prediction)))
    return round(prediction, 1)


if __name__ == "__main__":
    sample = {
        "Gender": "Female",
        "Age": 17,
        "Study_Time": 3,
        "Hours_Studied": 18,
        "Attendance": 90,
        "Previous_Grades": 75,
        "Parental_Education": "Bachelor",
        "Internet_Access": "Yes",
        "Extra_Activities": "Yes",
        "Sleep_Hours": 7.5,
        "Tutoring_Sessions": 2,
        "Family_Income": "Medium",
        "Motivation_Level": "High",
    }
    print("Predicted Final Score:", predict_score(sample))
