"""Input validation for casualty vitals (used before any ML/rule logic)."""
from __future__ import annotations

import math
from numbers import Real

from preprocess import AVPU_LEVELS, BLEEDING_LEVELS, INJURY_TYPES

# Wide physiological plausibility bounds (sensor-error filter, NOT clinical limits).
NUMERIC_RANGES = {
    "age": (0, 120),
    "heart_rate": (20, 250),
    "temperature_c": (25, 45),
    "systolic_bp": (40, 300),
    "diastolic_bp": (20, 200),
    "respiratory_rate": (1, 70),
    "spo2": (0, 100),
}
CATEGORICAL_ALLOWED = {
    "avpu": set(AVPU_LEVELS),
    "bleeding_indicator": set(BLEEDING_LEVELS),
    "injury_type": set(INJURY_TYPES),
}


class CasualtyValidationError(ValueError):
    """Raised when casualty input is missing, malformed, or implausible."""


def validate_casualty(casualty: dict) -> dict:
    """Return a shallow copy of `casualty` if valid, else raise CasualtyValidationError."""
    if not isinstance(casualty, dict):
        raise CasualtyValidationError("casualty must be a dict")

    errors: list[str] = []

    for field, (lo, hi) in NUMERIC_RANGES.items():
        if field not in casualty or casualty[field] is None:
            errors.append(f"{field}: missing")
            continue
        v = casualty[field]
        if isinstance(v, bool) or not isinstance(v, Real):
            errors.append(f"{field}: must be a number, got {type(v).__name__}")
        elif math.isnan(float(v)) or math.isinf(float(v)):
            errors.append(f"{field}: must be finite")
        elif not (lo <= v <= hi):
            errors.append(f"{field}: {v} outside plausible range [{lo}, {hi}]")

    for field, allowed in CATEGORICAL_ALLOWED.items():
        if field not in casualty or casualty[field] is None:
            errors.append(f"{field}: missing")
        elif casualty[field] not in allowed:
            errors.append(f"{field}: {casualty[field]!r} not in {sorted(allowed)}")

    # cross-field check (only if both values were individually valid numbers)
    if not any(e.startswith(("systolic_bp", "diastolic_bp")) for e in errors):
        if casualty["diastolic_bp"] > casualty["systolic_bp"]:
            errors.append("diastolic_bp cannot exceed systolic_bp")

    if errors:
        raise CasualtyValidationError("; ".join(errors))
    return dict(casualty)