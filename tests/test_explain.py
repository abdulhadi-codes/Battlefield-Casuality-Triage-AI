"""Phase 4C tests: explainer behaviour + input validation."""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest

from explain_casualty import CasualtyExplainer
from label_generation import compute_labels
from train import DATA_PATH, MODEL_OUT
from validation import CasualtyValidationError, validate_casualty

SICK = {
    "casualty_id": "C102", "age": 30,
    "heart_rate": 128, "temperature_c": 37.2,
    "systolic_bp": 88, "diastolic_bp": 55,
    "respiratory_rate": 30, "spo2": 88,
    "avpu": "V", "bleeding_indicator": "mild",
    "injury_type": "gunshot_wound",
}
HEALTHY = {
    "casualty_id": "C001", "age": 28,
    "heart_rate": 75, "temperature_c": 36.8,
    "systolic_bp": 125, "diastolic_bp": 80,
    "respiratory_rate": 14, "spo2": 98,
    "avpu": "A", "bleeding_indicator": "none",
    "injury_type": "fracture",
}


@pytest.fixture(scope="module")
def explainer():
    if not Path(MODEL_OUT).exists():
        pytest.skip("model not trained: run `python ml/train.py` first")
    return CasualtyExplainer()


# ---------- normal behaviour ----------

def test_healthy_casualty_is_green_with_no_reason_codes(explainer):
    r = explainer.explain(HEALTHY)
    assert r["rule_assessment"]["triage_category"] == "GREEN"
    assert r["rule_assessment"]["reason_codes"] == []
    assert r["ml_estimate"]["severity_score"] < 20


def test_sick_casualty_is_red(explainer):
    r = explainer.explain(SICK)
    assert r["rule_assessment"]["triage_category"] == "RED"
    assert r["rule_assessment"]["news2_score"] == 14
    assert len(r["rule_assessment"]["reason_codes"]) >= 4


def test_category_comes_from_rules_not_ml(explainer):
    r = explainer.explain(SICK)
    expected = compute_labels(pd.DataFrame([SICK])).iloc[0]["triage_category"]
    assert r["rule_assessment"]["triage_category"] == expected


def test_response_has_expected_keys_and_safe_wording(explainer):
    r = explainer.explain(SICK)
    for key in ("ml_estimate", "rule_assessment", "needs_review",
                "score_gap", "summary", "disclaimer"):
        assert key in r
    assert isinstance(r["needs_review"], bool)
    text = (r["summary"] + r["disclaimer"]).lower()
    assert "will die" not in text and "diagnos" not in text
    assert "medic" in r["disclaimer"].lower()


def test_score_is_within_0_100(explainer):
    for c in (SICK, HEALTHY):
        s = explainer.explain(c)["ml_estimate"]["severity_score"]
        assert 0 <= s <= 100


def test_top_k_limits_factors(explainer):
    r = explainer.explain(SICK, top_k=2)
    assert len(r["ml_estimate"]["contributing_factors"]) <= 2


def test_input_is_not_mutated(explainer):
    original = copy.deepcopy(SICK)
    explainer.explain(SICK)
    assert SICK == original


def test_additivity_holds_on_real_rows(explainer):
    if not Path(DATA_PATH).exists():
        pytest.skip("casualties_clean.csv missing: run `python ml/preprocess.py`")
    rows = pd.read_csv(DATA_PATH).sample(25, random_state=0).to_dict("records")
    for row in rows:
        r = explainer.explain(row)
        assert r["ml_estimate"]["additivity_error"] < 0.01


# ---------- invalid input ----------

def _with(**changes):
    c = dict(SICK)
    c.update(changes)
    return c


def _without(field):
    c = dict(SICK)
    c.pop(field)
    return c


INVALID_CASES = [
    pytest.param(_with(spo2=150), "spo2", id="spo2_above_100"),
    pytest.param(_with(spo2=-5), "spo2", id="spo2_negative"),
    pytest.param(_with(heart_rate=0), "heart_rate", id="hr_zero"),
    pytest.param(_with(respiratory_rate=500), "respiratory_rate", id="rr_absurd"),
    pytest.param(_with(temperature_c=100), "temperature_c", id="temp_absurd"),
    pytest.param(_with(avpu="X"), "avpu", id="unknown_avpu"),
    pytest.param(_with(bleeding_indicator="lots"), "bleeding_indicator", id="unknown_bleeding"),
    pytest.param(_with(injury_type="alien"), "injury_type", id="unknown_injury"),
    pytest.param(_without("spo2"), "spo2", id="missing_spo2"),
    pytest.param(_without("avpu"), "avpu", id="missing_avpu"),
    pytest.param(_with(heart_rate=None), "heart_rate", id="none_value"),
    pytest.param(_with(heart_rate=float("nan")), "heart_rate", id="nan_value"),
    pytest.param(_with(heart_rate="fast"), "heart_rate", id="string_number"),
    pytest.param(_with(heart_rate=True), "heart_rate", id="bool_as_number"),
    pytest.param(_with(systolic_bp=80, diastolic_bp=95), "diastolic_bp", id="dia_gt_sys"),
]


@pytest.mark.parametrize("bad, field", INVALID_CASES)
def test_invalid_input_is_rejected(explainer, bad, field):
    with pytest.raises(CasualtyValidationError) as exc:
        explainer.explain(bad)
    assert field in str(exc.value)


def test_non_dict_input_is_rejected():
    with pytest.raises(CasualtyValidationError):
        validate_casualty([1, 2, 3])


def test_multiple_errors_are_all_reported():
    with pytest.raises(CasualtyValidationError) as exc:
        validate_casualty(_with(spo2=150, avpu="X"))
    msg = str(exc.value)
    assert "spo2" in msg and "avpu" in msg


def test_valid_input_passes_and_extra_keys_are_ignored():
    out = validate_casualty(_with(data_source="synthetic", casualty_id="C9"))
    assert out["spo2"] == 88
    