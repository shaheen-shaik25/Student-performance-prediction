"""
model_training.py
------------------
Trains and compares multiple regression models to predict Final_Score,
then saves the best-performing model + preprocessing artifacts to
artifacts/ for use by predict.py and the Streamlit app.

Run with:
    python src/model_training.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline

from data_preprocessing import load_data, clean_data, get_feature_target_split, TARGET_COL
from feature_engineering import add_engineered_features, build_preprocessor
from utils import save_artifact, evaluate_regression, print_metrics, ARTIFACTS_DIR

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RANDOM_SEED = 42


def load_and_prepare():
    train_raw = load_data(DATA_DIR / "train.csv")
    test_raw = load_data(DATA_DIR / "test.csv")

    full = pd.concat([train_raw, test_raw], ignore_index=True)
    full = clean_data(full)
    full = add_engineered_features(full)

    X, y = get_feature_target_split(full, TARGET_COL)
    return X, y


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_SEED),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def main():
    print("Loading and preparing data...")
    X, y = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    preprocessor = build_preprocessor()

    results = {}
    fitted_pipelines = {}

    print("\nTraining and evaluating models...\n")
    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate_regression(y_test, preds)
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print_metrics(name, metrics)

    # Pick best model by R2 score
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_pipeline = fitted_pipelines[best_name]

    print(f"\nBest model: {best_name} (R2 = {results[best_name]['R2']:.4f})")

    # Save the full pipeline (preprocessing + model) as model.pkl
    save_artifact(best_pipeline, "model.pkl")

    # Also save the fitted preprocessor alone (acts as scaler.pkl)
    save_artifact(best_pipeline.named_steps["preprocessor"], "scaler.pkl")

    # Save the fitted OneHotEncoder alone (acts as encoder.pkl)
    fitted_ohe = best_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    save_artifact(fitted_ohe, "encoder.pkl")

    # Save a small results summary for the app / README
    results_df = pd.DataFrame(results).T
    results_df.index.name = "Model"
    results_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv")
    print(f"\nSaved artifacts to: {ARTIFACTS_DIR}")
    print(f"Best model name saved for reference: {best_name}")

    with open(ARTIFACTS_DIR / "best_model_name.txt", "w") as f:
        f.write(best_name)


if __name__ == "__main__":
    main()
