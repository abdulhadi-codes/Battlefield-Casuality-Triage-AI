"""
Deterministic severity/triage label generator.

WHY THIS FILE EXISTS
---------------------
No dataset -- real or synthetic -- contains ground-truth "severity" or
"triage category" labels for this project. Rather than inventing an
arbitrary scoring rule, we base it on NEWS2 (National Early Warning Score 2,
Royal College of Physicians, UK): a real, published, widely-deployed early
warning score built from exactly the vitals we have (respiratory rate,
SpO2, systolic BP, heart rate, temperature, consciousness).

IMPORTANT CAVEAT (also goes in the README):
NEWS2 is designed to detect *ward-patient deterioration* -- it is NOT a
validated trauma or battlefield triage protocol (real trauma triage uses
systems like START/SALT, which require injury assessment, not just
vitals). We use NEWS2 here as a well-grounded, transparent severity PROXY,
not as a claim that this project implements clinical trauma triage.
We extend it with a bleeding_indicator bonus for trauma relevance --
that extension is OUR OWN addition, not part of validated NEWS2, and is
clearly separated in the code below.

This module is intentionally rule-based and deterministic. Phase 3's ML
model is trained to predict the output of this function -- the point is
for the model to generalize/smooth this rule (and later, in Phase 5+,
handle missing/streaming data it wasn't hand-coded for), not to replace
clinical judgment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Resolved from this file's own location - runnable regardless of the

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "casualties_clean.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "casualties_labeled.csv"


def _news2_respiratory_rate(rr: float) -> int:
    if rr <= 8:
        return 3
    if rr <= 11:
        return 1
    if rr <= 20:
        return 0
    if rr <= 24:
        return 2
    return 3


def _news2_spo2(spo2: float) -> int:
    # "Scale 1" -- assumes room air. We don't track supplemental oxygen in
    # this project, so Scale 2 (used for patients on O2 with target range
    # 88-92%) is out of scope. Documented limitation, not silently ignored.
    if spo2 <= 91:
        return 3
    if spo2 <= 93:
        return 2
    if spo2 <= 95:
        return 1
    return 0


def _news2_systolic_bp(sbp: float) -> int:
    if sbp <= 90:
        return 3
    if sbp <= 100:
        return 2
    if sbp <= 110:
        return 1
    if sbp <= 219:
        return 0
    return 3


def _news2_heart_rate(hr: float) -> int:
    if hr <= 40:
        return 3
    if hr <= 50:
        return 1
    if hr <= 90:
        return 0
    if hr <= 110:
        return 1
    if hr <= 130:
        return 2
    return 3


def _news2_temperature(temp_c: float) -> int:
    if temp_c <= 35.0:
        return 3
    if temp_c <= 36.0:
        return 1
    if temp_c <= 38.0:
        return 0
    if temp_c <= 39.0:
        return 1
    return 2


def _news2_consciousness(avpu: str) -> int:
    # Standard NEWS2: any deviation from "Alert" scores the maximum.
    return 0 if avpu == "A" else 3


# --- Our own trauma-context extension (NOT part of validated NEWS2) ---
_BLEEDING_BONUS = {"none": 0, "mild": 1, "severe": 3}


def compute_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds label columns to a casualty dataframe:
      - news2_score        : standard NEWS2 total (0-20ish), room-air assumed
      - max_single_param    : highest single-component score (NEWS2 "red flag" rule)
      - bleeding_bonus       : our own trauma extension, NOT part of NEWS2
      - severity_score       : combined score, scaled to 0-100
      - triage_category      : RED / YELLOW / GREEN / BLACK (prototype only)

    Requires columns: respiratory_rate, spo2, systolic_bp, heart_rate,
    temperature_c, avpu, bleeding_indicator.
    """
    df = df.copy()

    components = pd.DataFrame({
        "rr": df["respiratory_rate"].apply(_news2_respiratory_rate),
        "spo2": df["spo2"].apply(_news2_spo2),
        "sbp": df["systolic_bp"].apply(_news2_systolic_bp),
        "hr": df["heart_rate"].apply(_news2_heart_rate),
        "temp": df["temperature_c"].apply(_news2_temperature),
        "avpu": df["avpu"].apply(_news2_consciousness),
    })

    df["news2_score"] = components.sum(axis=1)
    df["max_single_param"] = components.max(axis=1)
    df["bleeding_bonus"] = df["bleeding_indicator"].map(_BLEEDING_BONUS)

    combined = df["news2_score"] + df["bleeding_bonus"]
    # max possible: NEWS2 (~18, since SpO2+RR+SBP+HR+temp+avpu caps ~ 3+3+3+3+2+3=17..let's just
    # normalize by observed theoretical max) + bleeding bonus (3)
    theoretical_max = 3 + 3 + 3 + 3 + 2 + 3 + 3  # rr+spo2+sbp+hr+temp+avpu+bleeding
    df["severity_score"] = (combined / theoretical_max * 100).round(1).clip(0, 100)

    def _categorize(row) -> str:
        # Prototype categories only -- real triage protocols (START/SALT)
        # vary by setting and require injury assessment beyond vitals.
        # BLACK is deliberately narrow: reserved for a catastrophic
        # combination, not just a high score, since a real "expectant"
        # categorization is a resource/survivability judgment call that
        # is explicitly out of scope for this MVP's automation.
        #
        # NOTE: an earlier version required avpu=='U' AND bleeding=='severe'
        # AND news2>=12 simultaneously -- on this dataset that combination
        # never occurred (each condition individually is rare; their joint
        # occurrence at n=1665 was zero), so BLACK was unreachable. Relaxed
        # to an OR of two catastrophic-but-plausible combinations.
        if (row["avpu"] == "U" and row["news2_score"] >= 10) or \
           (row["bleeding_indicator"] == "severe" and row["news2_score"] >= 10):
            return "BLACK"
        if row["news2_score"] >= 7 or row["max_single_param"] == 3:
            return "RED"
        if row["news2_score"] >= 5:
            return "YELLOW"
        return "GREEN"

    df["triage_category"] = df.apply(_categorize, axis=1)
    return df


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    labeled = compute_labels(df)
    print("severity_score describe:")
    print(labeled["severity_score"].describe())
    print()
    print("triage_category distribution:")
    print(labeled["triage_category"].value_counts())
    print()
    print("mean severity_score by triage_category:")
    print(labeled.groupby("triage_category")["severity_score"].mean()
          .reindex(["GREEN", "YELLOW", "RED", "BLACK"]))
    labeled.to_csv(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}")