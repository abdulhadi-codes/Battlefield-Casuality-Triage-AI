"""Generate report figures. Run from the project root: python ml/make_figures.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from label_generation import compute_labels  # noqa: E402
from train import CATEGORICAL_FEATURES, DATA_PATH, MODEL_OUT, NUMERIC_FEATURES, add_sensor_noise  # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((ROOT / "docs" / "evaluation_results.json").read_text())

# 4. calibration
cal = pd.DataFrame(res["calibration_deciles"])
plt.figure(figsize=(5, 5))
plt.plot(cal.mean_true, cal.mean_predicted, "o-", label="model")
plt.plot([0, 50], [0, 50], "k--", label="perfect")
plt.xlabel("mean true severity score"); plt.ylabel("mean predicted score")
plt.title("Calibration by decile (vs proxy score)"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "calibration.png", dpi=150); plt.close()

# 5. threshold trade-off
sw = pd.DataFrame(res["ml_score_as_high_risk_detector"]["score_threshold_sweep"])
plt.figure(figsize=(6, 4))
plt.plot(sw.threshold, sw.recall, "o-", label="recall (RED/BLACK)")
plt.plot(sw.threshold, sw.precision, "s-", label="precision")
plt.xlabel("score threshold"); plt.title("Alert threshold trade-off"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "threshold_tradeoff.png", dpi=150); plt.close()

# 7 + 9. confusion matrix (rule on noisy vitals) and predicted-vs-true scatter
df = pd.read_csv(DATA_PATH)
true = compute_labels(df)
noisy = add_sensor_noise(df)
noisy_lab = compute_labels(noisy)
_, te = train_test_split(df.index, test_size=0.2, random_state=42)
order = ["GREEN", "YELLOW", "RED", "BLACK"]
cm = confusion_matrix(true.loc[te, "triage_category"], noisy_lab.loc[te, "triage_category"], labels=order)
ConfusionMatrixDisplay(cm, display_labels=order).plot(cmap="Blues", values_format="d")
plt.title("True category (rows) vs category from noisy vitals (cols)"); plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

pipe = joblib.load(MODEL_OUT)["pipeline"]
pred = np.clip(pipe.predict(noisy.loc[te, NUMERIC_FEATURES + CATEGORICAL_FEATURES]), 0, 100)
plt.figure(figsize=(5, 5))
plt.scatter(true.loc[te, "severity_score"], pred, s=8, alpha=0.5)
plt.plot([0, 60], [0, 60], "k--")
plt.xlabel("true severity score"); plt.ylabel("predicted"); plt.title("Predicted vs true (test set)")
plt.tight_layout(); plt.savefig(OUT / "pred_vs_true.png", dpi=150); plt.close()

# 6. category distribution
true["triage_category"].value_counts().reindex(order).plot.bar(color=["green", "gold", "red", "black"])
plt.title("Category distribution (proxy labels)"); plt.ylabel("casualties"); plt.tight_layout()
plt.savefig(OUT / "category_distribution.png", dpi=150); plt.close()

print("saved figures to", OUT)