"""Evaluation: ML, safety, latency and optimizer numbers for the report.
Run from the project root:  python ml/evaluate.py
Writes docs/evaluation_results.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["TRIAGE_DB"] = ":memory:"  # API timing must not touch the real database

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sklearn.metrics import (average_precision_score, mean_absolute_error,  # noqa: E402
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split  # noqa: E402

from backend.app.main import app  # noqa: E402
from explain_casualty import CasualtyExplainer  # noqa: E402
from label_generation import compute_labels  # noqa: E402
from optimization.allocator import allocate  # noqa: E402
from train import (CATEGORICAL_FEATURES, DATA_PATH, MODEL_OUT,  # noqa: E402
                   NUMERIC_FEATURES, add_sensor_noise)

RESOURCES = {"bed": 5, "trauma_team": 2, "oxygen": 3, "blood": 2, "operating_room": 1}


def timing(seconds: list[float]) -> dict:
    a = np.array(seconds) * 1000
    return {"mean_ms": round(float(a.mean()), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1),
            "max_ms": round(float(a.max()), 1)}


def main() -> None:
    res: dict = {}
    df = pd.read_csv(DATA_PATH)
    labeled = compute_labels(df)             # true labels from CLEAN vitals
    noisy = add_sensor_noise(df)             # simulated sensor noise on inputs
    noisy_labeled = compute_labels(noisy)    # what the RULE alone would say on noisy vitals

    _, idx_te = train_test_split(df.index, test_size=0.2, random_state=42)  # same split as train.py
    pipe = joblib.load(MODEL_OUT)["pipeline"]
    X_te = noisy.loc[idx_te, NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_te = labeled.loc[idx_te, "severity_score"].to_numpy()
    pred = np.clip(pipe.predict(X_te), 0, 100)

    # ---- 1. Regression quality ----
    res["regression"] = {
        "n_test": int(len(idx_te)),
        "rmse": round(float(mean_squared_error(y_te, pred) ** 0.5), 2),
        "mae": round(float(mean_absolute_error(y_te, pred)), 2),
        "r2": round(float(r2_score(y_te, pred)), 4),
    }

    # ---- 2. High-risk (RED/BLACK) detection: false negatives matter most ----
    true_high = labeled.loc[idx_te, "triage_category"].isin(["RED", "BLACK"]).to_numpy()
    rule_high = noisy_labeled.loc[idx_te, "triage_category"].isin(["RED", "BLACK"]).to_numpy()
    tp = int((true_high & rule_high).sum())
    fn = int((true_high & ~rule_high).sum())
    fp = int((~true_high & rule_high).sum())
    res["rule_on_noisy_vitals"] = {
        "true_high_risk": int(true_high.sum()),
        "missed_high_risk_FN": fn, "false_alarms_FP": fp,
        "recall": round(tp / max(tp + fn, 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
    }
    ml = {}
    if 0 < true_high.sum() < len(true_high):
        ml["roc_auc"] = round(float(roc_auc_score(true_high, pred)), 4)
        ml["pr_auc"] = round(float(average_precision_score(true_high, pred)), 4)
    sweep = []
    for t in (10, 15, 20, 25, 30, 35):
        flag = pred >= t
        tp_t = int((true_high & flag).sum())
        sweep.append({"threshold": t,
                      "recall": round(tp_t / max(int(true_high.sum()), 1), 4),
                      "precision": round(tp_t / max(int(flag.sum()), 1), 4),
                      "missed_FN": int((true_high & ~flag).sum())})
    ml["score_threshold_sweep"] = sweep
    res["ml_score_as_high_risk_detector"] = ml

    # ---- 3. Calibration of the score (predicted vs true, by decile) ----
    bins = pd.qcut(pd.Series(pred), 10, duplicates="drop")
    cal = (pd.DataFrame({"pred": pred, "true": y_te}).groupby(bins, observed=True).mean().round(2))
    res["calibration_deciles"] = [{"mean_predicted": float(r.pred), "mean_true": float(r.true)}
                                  for r in cal.itertuples()]
    res["calibration_max_gap"] = round(float((cal["pred"] - cal["true"]).abs().max()), 2)

    # ---- 4. How often would the review flag fire? ----
    gap = np.abs(pred - noisy_labeled.loc[idx_te, "severity_score"].to_numpy())
    res["needs_review_rate"] = round(float((gap > 10).mean()), 4)

    # ---- 5. Prediction + explanation latency ----
    explainer = CasualtyExplainer()
    rows = json.loads(df.sample(50, random_state=1).to_json(orient="records"))
    explainer.explain(rows[0])  # warm-up
    times = []
    for r in rows:
        t0 = time.perf_counter()
        explainer.explain(r)
        times.append(time.perf_counter() - t0)
    res["explain_latency"] = timing(times)

    # ---- 6. Optimizer time and resource utilization ----
    res["optimizer"] = {}
    for n in (20, 200):
        s = labeled.sample(n, random_state=3)
        cas = [{"casualty_id": f"C{i}", "triage_category": r.triage_category,
                "severity_score": r.severity_score, "spo2": r.spo2,
                "bleeding_indicator": r.bleeding_indicator}
               for i, r in enumerate(s.itertuples())]
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            plan = allocate(cas, RESOURCES)
            times.append(time.perf_counter() - t0)
        res["optimizer"][f"n={n}"] = {
            **timing(times),
            "allocated": len(plan["allocated"]), "deferred": len(plan["deferred"]),
            "medic_decision_required": len(plan["medic_decision_required"]),
            "utilization_pct": {k: round(100 * (RESOURCES[k] - plan["remaining"][k]) / RESOURCES[k])
                                for k in RESOURCES},
        }

    # ---- 7. End-to-end API latency (in-process, so no network time) ----
    payloads = [{k: v for k, v in r.items() if k not in ("casualty_id", "data_source")} for r in rows]
    times = []
    with TestClient(app) as client:
        for i, p in enumerate(payloads[:30]):
            t0 = time.perf_counter()
            ok = client.post(f"/casualties/E{i:03d}/vitals", json=p).status_code == 200
            times.append(time.perf_counter() - t0)
            assert ok, "API rejected a clean row"
    res["api_post_vitals_latency"] = timing(times)
    res["api_throughput_per_s"] = round(1 / (sum(times) / len(times)), 1)

    out = ROOT / "docs" / "evaluation_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()