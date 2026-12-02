"""
Phase 3: train a severity-score regressor.

WHAT THE MODEL IS ACTUALLY LEARNING
------------------------------------
severity_score (from label_generation.py) is a deterministic function of
clean vitals. Training on clean vitals -> clean label would just be
function inversion, not a meaningful ML task. Instead, we simulate
realistic sensor measurement noise on the INPUT features (as a real
wearable would produce), while the TARGET remains the score computed from
the true underlying vitals. The model's real job: recover the correct
severity despite noisy sensor input. This directly foreshadows Phase 5
(streaming sensor simulator), which will inject the same kind of noise.

The rule-based triage_category is NOT predicted by this model and is never
derived from its output -- it stays a deterministic function of vitals,
per the project's core safety rule (ML estimates, rules decide category).

Run:
    python3 ml/train.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from label_generation import compute_labels

# Resolved from this file's own location -- runnable regardless of the
# caller's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "casualties_clean.csv"
MODEL_OUT = PROJECT_ROOT / "ml" / "artifacts" / "severity_model.joblib"

NUMERIC_FEATURES = [
    "heart_rate", "temperature_c", "systolic_bp", "diastolic_bp",
    "respiratory_rate", "spo2", "age",
]
CATEGORICAL_FEATURES = ["avpu", "bleeding_indicator", "injury_type"]

# Plausible wearable-sensor measurement noise (std dev), NOT a clinically
# validated noise model -- a reasonable simulation assumption, documented
# as such rather than presented as measured device specs.
SENSOR_NOISE_STD = {
    "heart_rate": 2.0,
    "temperature_c": 0.15,
    "systolic_bp": 4.0,
    "diastolic_bp": 4.0,
    "respiratory_rate": 1.5,
    "spo2": 1.5,
}


def add_sensor_noise(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()
    for col, std in SENSOR_NOISE_STD.items():
        noise = rng.normal(0, std, size=len(df))
        df[col] = df[col] + noise
    # physical bounds after noise injection
    df["spo2"] = df["spo2"].clip(0, 100)
    df["heart_rate"] = df["heart_rate"].clip(20, 250)
    df["respiratory_rate"] = df["respiratory_rate"].clip(1, 70)
    return df


def build_pipeline(model) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(name, y_true, y_pred) -> dict:
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:22s} RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:6.3f}")
    return {"name": name, "rmse": rmse, "mae": mae, "r2": r2}


def main():
    df = pd.read_csv(DATA_PATH)
    labeled = compute_labels(df)  # target computed from CLEAN vitals

    features_noisy = add_sensor_noise(df)  # inputs simulate sensor noise
    X = features_noisy[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = labeled["severity_score"]
    category_true = labeled["triage_category"]

    X_train, X_test, y_train, y_test, cat_train, cat_test = train_test_split(
        X, y, category_true, test_size=0.2, random_state=42
    )
    print(f"train: {len(X_train)}  test: {len(X_test)}\n")

    candidates = {
        "LinearRegression (baseline)": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42),
    }

    results = []
    pipelines = {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append(evaluate(name, y_test, pred))
        pipelines[name] = pipe

    best = min(results, key=lambda r: r["rmse"])
    best_name = best["name"]
    best_pipe = pipelines[best_name]
    print(f"\nselected model: {best_name} (lowest RMSE on noisy-input test set)")

    # --- Sanity baseline: how good is a model that ignores noise entirely,
    # i.e. just re-runs the deterministic rule on the NOISY vitals directly
    # (no ML at all)? This tells us whether ML is actually adding value
    # over "just apply the rule to whatever the sensor reports."
    noisy_labeled = compute_labels(features_noisy)
    rule_on_noisy_rmse = mean_squared_error(
        labeled["severity_score"], noisy_labeled["severity_score"]
    ) ** 0.5
    print(f"\n[reference] rule-directly-on-noisy-vitals RMSE vs true score: "
          f"{rule_on_noisy_rmse:.2f}")
    print(f"[reference] best ML model RMSE on held-out noisy vitals: "
          f"{best['rmse']:.2f}")

    # --- Category impact of sensor noise (rule always decides category,
    # so this measures how much noise alone can flip a triage category --
    # directly relevant to Part 6's false-negative concern) ---
    category_shift = (noisy_labeled["triage_category"] != labeled["triage_category"])
    print(f"\n[reference] rows where noisy-vitals category != true category: "
          f"{category_shift.sum()} / {len(df)} ({category_shift.mean()*100:.1f}%)")
    flipped = labeled.loc[category_shift, "triage_category"].value_counts()
    print("true category of flipped rows:")
    print(flipped)

    joblib.dump({"pipeline": best_pipe, "model_name": best_name,
                 "numeric_features": NUMERIC_FEATURES,
                 "categorical_features": CATEGORICAL_FEATURES}, MODEL_OUT)
    print(f"\nsaved best model to {MODEL_OUT}")


if __name__ == "__main__":
    main()