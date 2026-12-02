"""Phase 4B: explain ONE casualty (ML factors + rule reason codes)."""
from __future__ import annotations
from validation import CasualtyValidationError, validate_casualty  # noqa: F401import json
import json

import joblib
import numpy as np
import pandas as pd
import shap

from label_generation import (_BLEEDING_BONUS, _news2_consciousness,
                              _news2_heart_rate, _news2_respiratory_rate,
                              _news2_spo2, _news2_systolic_bp,
                              _news2_temperature, compute_labels)
from train import CATEGORICAL_FEATURES, MODEL_OUT, NUMERIC_FEATURES

# If ML score and rule score differ by more than this many severity points,
# flag for human review. 10 is an arbitrary prototype threshold, not clinical.
DISAGREEMENT_POINTS = 10.0

# rule component -> (readable label, NEWS2 scoring function)
RULE_COMPONENTS = {
    "respiratory_rate": ("respiratory rate", _news2_respiratory_rate),
    "spo2": ("SpO2", _news2_spo2),
    "systolic_bp": ("systolic BP", _news2_systolic_bp),
    "heart_rate": ("heart rate", _news2_heart_rate),
    "temperature_c": ("temperature", _news2_temperature),
    "avpu": ("consciousness (AVPU)", _news2_consciousness),
}

DISCLAIMER = ("Decision-support output from an academic prototype. "
              "The medic makes all clinical decisions.")


class CasualtyExplainer:
    def __init__(self, model_path=MODEL_OUT):
        artifact = joblib.load(model_path)
        self.pipe = artifact["pipeline"]
        self.prep = self.pipe.named_steps["preprocess"]
        self.model = self.pipe.named_steps["model"]
        # TreeExplainer: valid for GradientBoosting / RandomForest
        self.explainer = shap.TreeExplainer(self.model)
        names = [n.split("__", 1)[1] for n in self.prep.get_feature_names_out()]
        # map each encoded column back to its original feature
        self.groups = [
            n if n in NUMERIC_FEATURES
            else next(c for c in CATEGORICAL_FEATURES if n.startswith(c + "_"))
            for n in names
        ]

    def _ml_part(self, casualty: dict, top_k: int) -> dict:
        X = pd.DataFrame([casualty])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        Xt = self.prep.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)

        sv = self.explainer.shap_values(Xt)[0]
        raw = float(self.pipe.predict(X)[0])
        base = float(np.ravel(self.explainer.expected_value)[0])
        contrib = pd.Series(sv, index=self.groups).groupby(level=0).sum()

        # only factors pushing severity UP, largest first
        up = contrib[contrib > 0].sort_values(ascending=False).head(top_k)
        factors = [{
            "feature": f,
            "value": casualty[f],
            "contribution_points": round(float(c), 2),
        } for f, c in up.items()]

        return {
            "severity_score": round(float(np.clip(raw, 0, 100)), 1),
            "base_value": round(base, 2),
            "additivity_error": round(abs(base + float(sv.sum()) - raw), 6),
            "contributing_factors": factors,
        }

    @staticmethod
    def _rule_part(casualty: dict) -> dict:
        labeled = compute_labels(pd.DataFrame([casualty])).iloc[0]

        codes = []
        for col, (label, fn) in RULE_COMPONENTS.items():
            pts = int(fn(casualty[col]))
            if pts > 0:
                codes.append({"feature": col, "value": casualty[col],
                              "points": pts,
                              "note": f"{label} scored {pts}/3 on NEWS2"})
        bonus = int(_BLEEDING_BONUS[casualty["bleeding_indicator"]])
        if bonus > 0:
            codes.append({"feature": "bleeding_indicator",
                          "value": casualty["bleeding_indicator"],
                          "points": bonus,
                          "note": "bleeding bonus (project extension, not NEWS2)"})
        codes.sort(key=lambda c: c["points"], reverse=True)

        return {
            "triage_category": labeled["triage_category"],
            "rule_severity_score": float(labeled["severity_score"]),
            "news2_score": int(labeled["news2_score"]),
            "reason_codes": codes,
        }

    def explain(self, casualty: dict, top_k: int = 3) -> dict:
        casualty = validate_casualty(casualty) 
        ml = self._ml_part(casualty, top_k)
        rule = self._rule_part(casualty)
        gap = abs(ml["severity_score"] - rule["rule_severity_score"])
        names = ", ".join(f["feature"] for f in ml["contributing_factors"])
        return {
            "casualty_id": casualty.get("casualty_id"),
            "ml_estimate": ml,          # what the MODEL estimated
            "rule_assessment": rule,    # what the RULES say (decides category)
            "needs_review": bool(gap > DISAGREEMENT_POINTS),
            "score_gap": round(gap, 1),
            "summary": (f"Model-estimated severity score {ml['severity_score']}/100. "
                        f"Main contributing inputs: {names}."),
            "disclaimer": DISCLAIMER,
        }


if __name__ == "__main__":
    demo = {
        "casualty_id": "C102", "age": 30,
        "heart_rate": 128, "temperature_c": 37.2,
        "systolic_bp": 88, "diastolic_bp": 55,
        "respiratory_rate": 30, "spo2": 88,
        "avpu": "V", "bleeding_indicator": "mild",
        "injury_type": "gunshot_wound",
    }
    result = CasualtyExplainer().explain(demo)
    print(json.dumps(result, indent=2))
    assert result["ml_estimate"]["additivity_error"] < 0.01 