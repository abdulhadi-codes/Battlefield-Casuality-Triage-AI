import json

import pytest

from sensor_simulator.simulator import CasualtySimulator
from validation import CasualtyValidationError, validate_casualty



def dump(readings):
    return json.dumps(readings, sort_keys=True)  # NaN-safe equality


def test_same_seed_gives_identical_stream():
    a = list(CasualtySimulator(20, seed=7).stream(15))
    b = list(CasualtySimulator(20, seed=7).stream(15))
    assert dump(a) == dump(b)


def test_different_seed_gives_different_stream():
    a = list(CasualtySimulator(20, seed=1).stream(5))
    b = list(CasualtySimulator(20, seed=2).stream(5))
    assert dump(a) != dump(b)


def test_output_does_not_depend_on_call_order():
    sim1, sim2 = CasualtySimulator(20, seed=3), CasualtySimulator(20, seed=3)
    sim2.readings_at(9)  # touch a later tick first
    assert dump(sim1.readings_at(5)) == dump(sim2.readings_at(5))


def test_twenty_casualties_every_tick():
    readings = CasualtySimulator(20, seed=42).readings_at(0)
    assert len(readings) == 20
    assert len({r["casualty_id"] for r in readings}) == 20


def test_without_faults_every_reading_is_valid():
    for r in CasualtySimulator(20, seed=42, fault_rate=0.0).stream(60):
        validate_casualty(r)  # must not raise


def test_faults_are_rejected_and_clean_readings_pass():
    saw_fault = False
    for r in CasualtySimulator(20, seed=42, fault_rate=0.2).stream(30):
        if r["fault"]:
            saw_fault = True
            with pytest.raises(CasualtyValidationError):
                validate_casualty(r)
        else:
            validate_casualty(r)
    assert saw_fault


def test_rapid_crash_casualty_deteriorates_and_stable_does_not():
    sim = CasualtySimulator(40, seed=42, fault_rate=0.0)
    names = [c.scenario.name for c in sim.casualties]
    crash, stable = names.index("rapid_crash"), names.index("stable")
    first, last = sim.readings_at(0), sim.readings_at(40)
    assert last[crash]["heart_rate"] - first[crash]["heart_rate"] > 30
    assert last[crash]["spo2"] < 90
    assert abs(last[stable]["heart_rate"] - first[stable]["heart_rate"]) < 20