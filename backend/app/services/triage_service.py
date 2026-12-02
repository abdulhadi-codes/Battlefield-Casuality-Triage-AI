"""Thin wrapper around CasualtyExplainer: one place that knows how the ML side is built."""
# traiage_service.py
from __future__ import annotations

import math
from typing import Any

import numpy as np

from validation import CATEGORICAL_ALLOWED, NUMERIC_RANGES

# Only these keys reach the model; simulator extras (tick, timestamp_s, fault) are dropped.
ALLOWED_KEYS = set(NUMERIC_RANGES) | set(CATEGORICAL_ALLOWED) | {"casualty_id"}


def build_explainer():
    """EDIT HERE if CasualtyExplainer needs arguments (model path, etc.)."""
    from explain_casualty import CasualtyExplainer

    return CasualtyExplainer()


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays (and NaN) into plain JSON-safe Python."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


class TriageService:
    def __init__(self, explainer=None):
        self.explainer = explainer or build_explainer()

    def assess(self, casualty: dict, top_k: int = 3) -> dict:
        model_input = {k: v for k, v in casualty.items() if k in ALLOWED_KEYS}
        # explain() validates first and raises CasualtyValidationError (handled in main.py -> 422)
        return to_jsonable(self.explainer.explain(model_input, top_k=top_k))