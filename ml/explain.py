"""
Phase 4: explainability.

Produces a per-casualty "contributing factors" breakdown from the trained
severity model, using SHAP (SHapley Additive exPlanations).

LANGUAGE RULE (see Part 7 of the project spec): explanations are phrased as
"the model estimated elevated severity based on these input features," never
as a diagnosis or prognosis ("patient will die"). This file enforces that
phrasing at the code level, not just as a comment -- see PHRASES below.

The model pipeline one-hot encodes avpu/bleeding_indicator/injury_type, so
SHAP values come back per *encoded* column (e.g. "avpu_U"), not per original
feature. We map these back to the original feature for readable output.

Run:
    python3 ml/explain.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from label_generation import compute_labels
from train import NUMERIC_FEATURES, CATEGORICAL_FEATURES, add_sensor_noise

# Resolved from this file's own location  runnable regardless

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "severity_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "casualties_clean.csv"


NUMERIC_BANDS = {
    "heart_rate": dict(low_max=60, high_min=100,
                        low="low heart rate", normal="heart rate within normal range",
                        high="elevated heart rate"),
    "temperature_c": dict(low_max=36.0, high_min=37.5,
                           low="low temperature", normal="temperature within normal range",
                           high="elevated temperature"),
    "systolic_bp": dict(low_max=100, high_min=140,
                         low="low systolic blood pressure", normal="systolic blood pressure within normal range",
                         high="elevated systolic blood pressure"),
    "diastolic_bp": dict(low_max=60, high_min=90,
                          low="low diastolic blood pressure", normal="diastolic blood pressure within normal range",
                          high="elevated diastolic blood pressure"),
    "respiratory_rate": dict(low_max=12, high_min=20,
                              low="low respiratory rate", normal="respiratory rate within normal range",
                              high="elevated respiratory rate"),
    # SpO2 has no clinically meaningful "high" concern (100% is simply
    # normal) -- high_min set above the physical maximum so that branch
    # never fires.
    "spo2": dict(low_max=95, high_min=101,
                 low="low oxygen saturation (SpO2)", normal="normal-range oxygen saturation",
                 high="normal-range oxygen saturation"),
    "age": dict(low_max=0, high_min=200,
                low="younger age", normal="age not a notable factor", high="older age"),
}

CATEGORICAL_PHRASES = {
    "avpu": "reduced consciousness level (AVPU below Alert)",
    "bleeding_indicator": "reported bleeding severity",
    "injury_type": "injury type",
}


def _original_feature_name(encoded_name: str) -> str:
    """Map a one-hot encoded column name (e.g. 'cat__avpu_U') back to its
    original feature name (e.g. 'avpu')."""
    base = encoded_name.split("__")[-1]  # strip ColumnTransformer prefix
    for cat_feat in CATEGORICAL_FEATURES:
        if base.startswith(cat_feat + "_"):
            return cat_feat
    return base  # numeric features pass through with unchanged name


def _phrase_for(encoded_name: str, raw_row: pd.Series) -> str:
    orig = _original_feature_name(encoded_name)
    if orig in NUMERIC_BANDS:
        band = NUMERIC_BANDS[orig]
        val = raw_row.get(orig, None)
        if val is None:
            return orig
        if val < band["low_max"]:
            return band["low"]
        if val >= band["high_min"]:
            return band["high"]
        return band["normal"]
    return CATEGORICAL_PHRASES.get(orig, orig)


def build_explainer():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    return artifact, preprocess, model, explainer


def explain_casualty(idx: int, X: pd.DataFrame, casualty_ids: pd.Series,
                      pred_scores: np.ndarray, category: pd.Series,
                      shap_values: np.ndarray, encoded_columns: list[str],
                      top_k: int = 3) -> str:
    row_shap = shap_values[idx]
    row_raw = X.iloc[idx]

    # Collapse one-hot columns back to their original feature, keeping
    # only each feature's strongest contribution -- otherwise a single
    # categorical feature (e.g. injury_type) can show up multiple times
    
    by_feature: dict[str, tuple[str, float]] = {}
    for name, val in zip(encoded_columns, row_shap):
        orig = _original_feature_name(name)
        if orig not in by_feature or val > by_feature[orig][1]:
            by_feature[orig] = (name, val)

    contributions = sorted(by_feature.values(), key=lambda t: t[1], reverse=True)
    # Threshold set relative to the real contribution scale observed in
    
    top_positive = [c for c in contributions if c[1] > 1.0][:top_k]

    lines = [
        f"Casualty: {casualty_ids.iloc[idx]}",
        f"Severity Score (model estimate): {pred_scores[idx]:.1f} / 100",
        f"Triage Category (rule-based, not from this model): {category.iloc[idx]}",
        "Contributing factors (model estimate, not a diagnosis):",
    ]
    if not top_positive:
        lines.append("  - no single feature stood out; vitals broadly within range")
    else:
        for name, val in top_positive:
            phrase = _phrase_for(name, row_raw)
            lines.append(f"  - {phrase} (contribution: +{val:.1f})")
    return "\n".join(lines)


def main():
    artifact, preprocess, model, explainer = build_explainer()
    numeric = artifact["numeric_features"]
    categorical = artifact["categorical_features"]

    df = pd.read_csv(DATA_PATH)
    labeled = compute_labels(df)
    noisy = add_sensor_noise(df, seed=99)  # different seed than training test split, fresh sample
    X = noisy[numeric + categorical]

    X_transformed = preprocess.transform(X)
    encoded_columns = list(preprocess.get_feature_names_out())

    shap_values = explainer.shap_values(X_transformed)
    # Regressors are not inherently bounded to the training label's range
   
    pred_scores = np.clip(model.predict(X_transformed), 0, 100)

    # check: injury_type was assigned independently of sevrity
   
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=encoded_columns).sort_values(ascending=False)
    print("Global feature importance (mean |SHAP|), top 10:")
    print(importance.head(10))
    print()

    injury_cols = [c for c in encoded_columns if "injury_type" in c]
    injury_importance = importance[injury_cols].sum()
    total_importance = importance.sum()
    print(f"[sanity check] injury_type total importance share: "
          f"{injury_importance/total_importance*100:.1f}% "
          f"(expected near-zero -- it was assigned independently of severity)")
    print()

    # Example per-casualty explanations: highest-severity, a borderline
    
    order = np.argsort(-pred_scores)
    examples = {
        "highest predicted severity": order[0],
        "median severity": order[len(order) // 2],
        "lowest predicted severity": order[-1],
    }
    for label, idx in examples.items():
        print(f" Example: {label} ")
        print(explain_casualty(
            idx, X, noisy["casualty_id"], pred_scores, labeled["triage_category"],
            shap_values, encoded_columns,
        ))
        print()


if __name__ == "__main__":
    main()