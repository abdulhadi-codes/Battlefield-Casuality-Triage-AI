"""
Phase 2 preprocessing pipeline.

Turns the raw Sepsis Heterogeneous Clinical Dataset into a cleaned,
casualty-shaped dataset ready for Phase 3 model training.

Steps (see project chat log for the Problem -> Options -> Decision -> Reason
behind each one):
  1. Load raw data.
  2. Cross-field validation: drop rows with diastolic BP > systolic BP.
  3. Drop lab-only columns not available from a wearable sensor.
  4. Median-impute missing values in the remaining vital columns.
  5. Add synthetic casualty fields (age, AVPU, bleeding_indicator,
     injury_type, casualty_id), clearly flagged as synthetic.

Run:
    python3 ml/preprocess.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Resolved from this file's own location, not the caller's current
# directory -- makes this script runnable from anywhere, not just when
# invoked with the project root as the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Sepsis_dataset_uth.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "casualties_clean.csv"

VITAL_COLUMNS = [
    "Heart_Rate", "Temperature", "BP_Systolic", "BP_Diastolic",
    "Respiratory_Rate", "Oxygen",
]
DROP_COLUMNS = ["WBC_Count", "Lactate_mmol_L", "Platelet_Count", "Sepsis_Flag"]

RENAME_MAP = {
    "Heart_Rate": "heart_rate",
    "Temperature": "temperature_c",
    "BP_Systolic": "systolic_bp",
    "BP_Diastolic": "diastolic_bp",
    "Respiratory_Rate": "respiratory_rate",
    "Oxygen": "spo2",
}

AVPU_LEVELS = ["A", "V", "P", "U"]  # Alert, Voice, Pain, Unresponsive
BLEEDING_LEVELS = ["none", "mild", "severe"]
INJURY_TYPES = [
    "gunshot_wound", "blast_trauma", "shrapnel", "fracture", "burn", "other",
]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_cross_field(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows that are physiologically impossible (diastolic > systolic).
    Rows where BP is simply MISSING must NOT be caught here -- NaN
    comparisons evaluate to False in pandas, so a naive `<=` mask would
    silently drop missing-but-fixable rows too. We only flag rows where
    both values are present AND invalid.
    """
    before = len(df)
    both_present = df["BP_Diastolic"].notna() & df["BP_Systolic"].notna()
    is_invalid = both_present & (df["BP_Diastolic"] > df["BP_Systolic"])
    dropped = int(is_invalid.sum())
    print(f"[validate_cross_field] dropped {dropped} rows "
          f"(diastolic > systolic) out of {before}")
    return df.loc[~is_invalid].reset_index(drop=True)


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=DROP_COLUMNS)


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute the vital columns. Reports how much was imputed."""
    df = df.copy()
    for col in VITAL_COLUMNS:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            median = df[col].median()
            df[col] = df[col].fillna(median)
            print(f"[impute_missing] {col}: filled {n_missing} values "
                  f"with median={median:.2f}")
    return df


def _instability_score(row: pd.Series) -> float:
    """
    Heuristic 0-1 physiological instability proxy, built only from real
    vitals. This is NOT a clinical score (not NEWS/qSOFA) -- it exists only
    to make synthetic AVPU/bleeding correlate plausibly with how deranged
    the real vitals are, instead of being sampled independently.
    """
    shock_index = row["Heart_Rate"] / max(row["BP_Systolic"], 1)
    shock_component = np.clip((shock_index - 0.5) / 1.0, 0, 1)  # >1.5 is severe shock
    spo2_component = np.clip((96 - row["Oxygen"]) / 20, 0, 1)
    resp_component = np.clip((row["Respiratory_Rate"] - 20) / 20, 0, 1)
    score = 0.4 * shock_component + 0.35 * spo2_component + 0.25 * resp_component
    return float(np.clip(score, 0, 1))


def add_synthetic_casualty_fields(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Adds fields no sepsis dataset contains: age, AVPU, bleeding_indicator,
    injury_type, casualty_id, data_source flag.

    AVPU and bleeding_indicator are sampled with probabilities biased by
    `_instability_score` computed from the REAL vitals -- age and
    injury_type are sampled independently, since there's no physiological
    relationship worth simulating for those in the MVP.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)

    instability = df.apply(_instability_score, axis=1).to_numpy()

    avpu = np.empty(n, dtype=object)
    bleeding = np.empty(n, dtype=object)
    for i, s in enumerate(instability):
        # higher instability -> more probability mass on worse AVPU / bleeding
        avpu_probs = np.array([1 - s, 0.5 * s, 0.35 * s, 0.15 * s])
        avpu_probs = avpu_probs / avpu_probs.sum()
        avpu[i] = rng.choice(AVPU_LEVELS, p=avpu_probs)

        bleed_probs = np.array([1 - s, 0.6 * s, 0.4 * s])
        bleed_probs = bleed_probs / bleed_probs.sum()
        bleeding[i] = rng.choice(BLEEDING_LEVELS, p=bleed_probs)

    df["age"] = rng.integers(18, 55, size=n)
    df["avpu"] = avpu
    df["bleeding_indicator"] = bleeding
    df["injury_type"] = rng.choice(INJURY_TYPES, size=n)
    df["casualty_id"] = [f"C{1000 + i}" for i in range(n)]
    df["data_source"] = "real_vitals+synthetic_context"

    return df


def run_pipeline() -> pd.DataFrame:
    df = load_raw()
    print(f"loaded {len(df)} raw rows")

    df = validate_cross_field(df)
    df = impute_missing(df)
    df = add_synthetic_casualty_fields(df)
    df = drop_unused_columns(df)
    df = df.rename(columns=RENAME_MAP)

    ordered_cols = (
        ["casualty_id", "age"]
        + list(RENAME_MAP.values())
        + ["avpu", "bleeding_indicator", "injury_type", "data_source"]
    )
    df = df[ordered_cols]

    assert df.isnull().sum().sum() == 0, "unexpected nulls remain after pipeline"
    assert (df["diastolic_bp"] <= df["systolic_bp"]).all(), \
        "cross-field validation failed to hold"

    print(f"\nfinal shape: {df.shape}")
    return df


if __name__ == "__main__":
    result = run_pipeline()
    result.to_csv(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}")
    print("\nsample rows:")
    print(result.head(5).to_string())
    print("\nAVPU distribution:")
    print(result["avpu"].value_counts())
    print("\nbleeding_indicator distribution:")
    print(result["bleeding_indicator"].value_counts())