"""
Wraps the trained model + rule-based triage logic for the API layer.

REUSE, NOT REIMPLEMENTATION: this deliberately imports the exact phrase
logic from ml/explain.py (including its low/normal/high band fix for the
SpO2 mislabeling bug) and the exact rule logic from ml/label_generation.py,
rather than rewriting either. A second copy of that logic would mean a
future fix to one wouldn't automatically apply to the other -- exactly the
kind of drift that caused real bugs earlier in this project.

STARTUP-TIME LOADING: the model and SHAP explainer are built ONCE at
import time (module load), not per-request. Rebuilding either per-request
would be wasteful and add needless latency -- see Part 19 of the project
spec ("load the trained model rather than retraining on every request").
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap

from .. import core  # noqa: F401  (ensures package init runs)
from ..core.paths import ML_DIR, MODEL_PATH

sys.path.insert(0, str(ML_DIR))
from label_generation import compute_labels  # noqa: E402
from train import NUMERIC_FEATURES, CATEGORICAL_FEATURES  # noqa: E402
from explain import _original_feature_name, _phrase_for  # noqa: E402


class SeverityService:
    def __init__(self):
        artifact = joblib.load(MODEL_PATH)
        self.pipeline = artifact["pipeline"]
        self.preprocess = self.pipeline.named_steps["preprocess"]
        self.model = self.pipeline.named_steps["model"]
        self.explainer = shap.TreeExplainer(self.model)

    def assess(self, age: int, avpu: str, bleeding_indicator: str,
               injury_type: str, vitals: dict, top_k: int = 3) -> dict:
        row = {**vitals, "age": age, "avpu": avpu,
               "bleeding_indicator": bleeding_indicator, "injury_type": injury_type}
        X = pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

        X_t = self.preprocess.transform(X)
        # Predictions are clipped to [0, 100] -- a regressor is not
        # inherently bounded to its training label's range (this caught a
        # real -4.6 score in Phase 4 before the clip was added).
        severity = float(np.clip(self.model.predict(X_t)[0], 0, 100))

        shap_values = self.explainer.shap_values(X_t)[0]
        encoded_columns = list(self.preprocess.get_feature_names_out())
        raw_row = X.iloc[0]

        by_feature: dict[str, tuple[str, float]] = {}
        for name, val in zip(encoded_columns, shap_values):
            orig = _original_feature_name(name)
            if orig not in by_feature or val > by_feature[orig][1]:
                by_feature[orig] = (name, val)
        contributions = sorted(by_feature.values(), key=lambda t: t[1], reverse=True)
        top_positive = [c for c in contributions if c[1] > 1.0][:top_k]

        factors = [
            {"factor": _phrase_for(name, raw_row), "contribution": round(float(val), 1)}
            for name, val in top_positive
        ]
        if not factors:
            factors = [{"factor": "no single feature stood out; vitals broadly within range",
                        "contribution": 0.0}]

        # Triage category: rule-based, computed the SAME way as everywhere
        # else in this project. Never derived from this model's output --
        # that separation is the core safety property of this system.
        category = compute_labels(pd.DataFrame([row]))["triage_category"].iloc[0]

        return {
            "severity_score": round(severity, 1),
            "triage_category": category,
            "contributing_factors": factors,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }


# Singleton, built once when this module is first imported (i.e. at app
# startup), not per-request.
severity_service = SeverityService()
