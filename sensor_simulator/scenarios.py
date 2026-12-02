"""Casualty trajectories: how the TRUE (noise-free) vitals evolve tick by tick."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Make ml/ importable no matter where the simulator is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from preprocess import AVPU_LEVELS, BLEEDING_LEVELS, INJURY_TYPES  # noqa: E402,F401

VITAL_FIELDS = (
    "heart_rate",
    "temperature_c",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
)

NORMAL = {"heart_rate": 78, "temperature_c": 36.8, "systolic_bp": 120,
          "diastolic_bp": 78, "respiratory_rate": 16, "spo2": 98}
MODERATE = {"heart_rate": 112, "temperature_c": 36.0, "systolic_bp": 100,
            "diastolic_bp": 62, "respiratory_rate": 23, "spo2": 93}
SHOCK = {"heart_rate": 142, "temperature_c": 35.2, "systolic_bp": 72,
         "diastolic_bp": 40, "respiratory_rate": 33, "spo2": 84}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def pick_level(levels, severity: float):
    """Map severity 0..1 onto an ordered category list.

    ASSUMES `levels` is ordered mildest -> most severe. Verify with:
    python -c "import sys; sys.path.insert(0,'ml'); import preprocess as p; print(p.AVPU_LEVELS, p.BLEEDING_LEVELS)"
    """
    return levels[round(severity * (len(levels) - 1))]


@dataclass(frozen=True)
class Scenario:
    name: str
    start: dict
    end: dict
    start_severity: float   # drives avpu / bleeding_indicator
    end_severity: float
    onset: int              # tick when the change begins
    duration: int           # ticks needed to reach `end`

    def progress(self, tick: int) -> float:
        if tick <= self.onset:
            return 0.0
        return min(1.0, (tick - self.onset) / self.duration)

    def true_state(self, tick: int) -> dict:
        t = self.progress(tick)
        state = {k: _lerp(self.start[k], self.end[k], t) for k in VITAL_FIELDS}
        sev = _lerp(self.start_severity, self.end_severity, t)
        state["avpu"] = pick_level(AVPU_LEVELS, sev)
        state["bleeding_indicator"] = pick_level(BLEEDING_LEVELS, sev)
        return state


SCENARIOS = {
    "stable": Scenario("stable", NORMAL, NORMAL, 0.0, 0.0, onset=0, duration=1),
    "slow_deterioration": Scenario("slow_deterioration", NORMAL, MODERATE, 0.0, 0.6, onset=5, duration=60),
    "rapid_crash": Scenario("rapid_crash", NORMAL, SHOCK, 0.0, 1.0, onset=10, duration=6),
    "recovering": Scenario("recovering", MODERATE, NORMAL, 0.6, 0.0, onset=5, duration=40),
}
# Mix used when assigning scenarios to casualties (same order as SCENARIOS).
SCENARIO_WEIGHTS = (0.40, 0.25, 0.15, 0.20)