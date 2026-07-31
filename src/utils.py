"""
utils.py
--------
Small shared helper functions (saving/loading artifacts, metrics).
"""

import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def save_artifact(obj, filename: str):
    path = ARTIFACTS_DIR / filename
    joblib.dump(obj, path)
    return path


def load_artifact(filename: str):
    path = ARTIFACTS_DIR / filename
    return joblib.load(path)


def evaluate_regression(y_true, y_pred) -> dict:
    """Compute MAE, MSE, RMSE, and R^2 for regression predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def print_metrics(name: str, metrics: dict):
    print(
        f"{name:25s} | MAE: {metrics['MAE']:.3f} | MSE: {metrics['MSE']:.3f} "
        f"| RMSE: {metrics['RMSE']:.3f} | R2: {metrics['R2']:.4f}"
    )
