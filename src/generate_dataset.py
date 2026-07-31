"""
generate_dataset.py
--------------------
Generates a realistic synthetic 'Student Performance' dataset that mirrors
the structure of the well-known UCI / Kaggle Student Performance datasets.

NOTE: This environment cannot reach kaggle.com or archive.ics.uci.edu, so
instead of downloading the dataset directly, we synthesize a dataset with
the same schema and realistic, non-trivial relationships between features
and the target (Final_Score). If you have network access, you can drop a
real train.csv/test.csv with the same column names into the data/ folder
and everything downstream (preprocessing, training, app) will work as-is.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SAMPLES = 2000

OUT_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_data(n=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n)
    age = rng.integers(15, 19, size=n)  # 15-18
    study_time = rng.integers(1, 5, size=n)  # weekly study time band (UCI style: 1-4)
    hours_studied = np.clip(rng.normal(15, 6, size=n), 1, 40)  # weekly hours studied
    attendance = np.clip(rng.normal(82, 12, size=n), 40, 100)  # attendance %
    previous_grades = np.clip(rng.normal(68, 15, size=n), 20, 100)  # previous exam marks
    parental_education = rng.choice(
        ["None", "High School", "Bachelor", "Master", "PhD"],
        size=n,
        p=[0.05, 0.35, 0.35, 0.18, 0.07],
    )
    internet_access = rng.choice(["Yes", "No"], size=n, p=[0.85, 0.15])
    extra_activities = rng.choice(["Yes", "No"], size=n, p=[0.45, 0.55])
    sleep_hours = np.clip(rng.normal(6.8, 1.3, size=n), 3, 10)
    tutoring_sessions = rng.integers(0, 6, size=n)  # sessions per month
    family_income = rng.choice(["Low", "Medium", "High"], size=n, p=[0.3, 0.5, 0.2])
    motivation_level = rng.choice(["Low", "Medium", "High"], size=n, p=[0.25, 0.5, 0.25])

    # ---- Encode ordinal effects for the underlying "true" score function ----
    parent_edu_map = {"None": 0, "High School": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
    income_map = {"Low": 0, "Medium": 1, "High": 2}
    motivation_map = {"Low": 0, "Medium": 1, "High": 2}

    parent_edu_score = np.vectorize(parent_edu_map.get)(parental_education)
    income_score = np.vectorize(income_map.get)(family_income)
    motivation_score = np.vectorize(motivation_map.get)(motivation_level)
    internet_score = (internet_access == "Yes").astype(int)
    activities_score = (extra_activities == "Yes").astype(int)

    # sleep has a diminishing-returns / inverted-U effect around ~7-8 hrs
    sleep_effect = -1.2 * (sleep_hours - 7.5) ** 2 + 10

    noise = rng.normal(0, 6, size=n)

    final_score = (
        0.35 * previous_grades
        + 0.9 * hours_studied
        + 0.25 * attendance
        + 2.2 * tutoring_sessions
        + 1.8 * parent_edu_score
        + 1.5 * income_score
        + 3.0 * motivation_score
        + 2.0 * internet_score
        + 1.0 * activities_score
        + sleep_effect
        - 0.8 * study_time  # study_time band already captured via hours_studied; slight redundancy penalty
        + noise
    )

    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame(
        {
            "Gender": gender,
            "Age": age,
            "Study_Time": study_time,
            "Hours_Studied": np.round(hours_studied, 1),
            "Attendance": np.round(attendance, 1),
            "Previous_Grades": np.round(previous_grades, 1),
            "Parental_Education": parental_education,
            "Internet_Access": internet_access,
            "Extra_Activities": extra_activities,
            "Sleep_Hours": np.round(sleep_hours, 1),
            "Tutoring_Sessions": tutoring_sessions,
            "Family_Income": family_income,
            "Motivation_Level": motivation_level,
            "Final_Score": np.round(final_score, 1),
        }
    )

    # Inject a small amount of missingness to make cleaning meaningful
    for col in ["Attendance", "Sleep_Hours", "Parental_Education"]:
        mask = rng.random(n) < 0.02
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_data()
    train_df = df.sample(frac=0.8, random_state=RANDOM_SEED)
    test_df = df.drop(train_df.index)

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print(f"Saved train.csv ({len(train_df)} rows) and test.csv ({len(test_df)} rows) to {OUT_DIR}")
