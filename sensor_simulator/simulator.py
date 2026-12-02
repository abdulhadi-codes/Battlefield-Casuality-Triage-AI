"""Seeded, reproducible vitals stream for N casualties.

Run:  python -m sensor_simulator.simulator --casualties 20 --ticks 30 --seed 42
"""
from __future__ import annotations


import argparse
import json
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from sensor_simulator.scenarios import (
    INJURY_TYPES,
    SCENARIOS,
    SCENARIO_WEIGHTS,
    VITAL_FIELDS,
    Scenario,
)
from validation import NUMERIC_RANGES

NOISE_SD = {"heart_rate": 3.0, "temperature_c": 0.15, "systolic_bp": 4.0,
            "diastolic_bp": 3.0, "respiratory_rate": 1.2, "spo2": 0.8}
INT_FIELDS = {"heart_rate", "systolic_bp", "diastolic_bp", "respiratory_rate", "spo2"}
FAULT_KINDS = ("dropout", "spike", "nan")


@dataclass(frozen=True)
class Casualty:
    casualty_id: str
    age: int
    injury_type: str
    scenario: Scenario


class CasualtySimulator:
    def __init__(self, n_casualties: int = 20, seed: int = 42,
                 fault_rate: float = 0.02, interval_s: int = 30):
        self.seed = seed
        self.fault_rate = fault_rate
        self.interval_s = interval_s

        # Setup draws use their own generator, so who-gets-which-scenario is fixed by the seed.
        rng = np.random.default_rng(seed)
        names = list(SCENARIOS)
        picks = rng.choice(len(names), size=n_casualties, p=SCENARIO_WEIGHTS)
        self.casualties = [
            Casualty(
                casualty_id=f"C{i + 1:03d}",
                age=int(rng.integers(18, 56)),
                injury_type=str(rng.choice(INJURY_TYPES)),
                scenario=SCENARIOS[names[p]],
            )
            for i, p in enumerate(picks)
        ]

    def _reading(self, tick: int, idx: int) -> dict:
        c = self.casualties[idx]
        # Fresh generator per (seed, tick, casualty): output never depends on call order.
        rng = np.random.default_rng([self.seed, tick, idx])
        state = c.scenario.true_state(tick)

        r = {
            "casualty_id": c.casualty_id,
            "tick": tick,
            "timestamp_s": tick * self.interval_s,
            "age": c.age,
            "injury_type": c.injury_type,
            "avpu": state["avpu"],
            "bleeding_indicator": state["bleeding_indicator"],
        }
        for f in VITAL_FIELDS:
            lo, hi = NUMERIC_RANGES[f]
            v = state[f] + rng.normal(0.0, NOISE_SD[f])
            v = min(max(v, lo), hi)
            r[f] = int(round(v)) if f in INT_FIELDS else round(float(v), 1)
        if r["diastolic_bp"] > r["systolic_bp"]:
            r["diastolic_bp"] = r["systolic_bp"]

        r["fault"] = None  # ground-truth label, handy for tests; the validator ignores it
        if rng.random() < self.fault_rate:
            self._inject_fault(r, rng)
        return r

    @staticmethod
    def _inject_fault(r: dict, rng: np.random.Generator) -> None:
        kind = FAULT_KINDS[int(rng.integers(len(FAULT_KINDS)))]
        field = VITAL_FIELDS[int(rng.integers(len(VITAL_FIELDS)))]
        if kind == "dropout":
            r[field] = None
        elif kind == "nan":
            r[field] = float("nan")
        else:  # spike: a physically impossible value
            r[field] = NUMERIC_RANGES[field][1] * 3
        r["fault"] = f"{kind}:{field}"

    def readings_at(self, tick: int) -> list[dict]:
        return [self._reading(tick, i) for i in range(len(self.casualties))]

    def stream(self, n_ticks: int, start_tick: int = 0) -> Iterator[dict]:
        for tick in range(start_tick, start_tick + n_ticks):
            yield from self.readings_at(tick)


def main() -> None:
    p = argparse.ArgumentParser(description="Emit simulated casualty vitals as JSON lines.")
    p.add_argument("--casualties", type=int, default=20)
    p.add_argument("--ticks", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fault-rate", type=float, default=0.02)
    p.add_argument("--delay", type=float, default=0.0, help="real seconds to sleep between ticks")
    a = p.parse_args()

    sim = CasualtySimulator(a.casualties, a.seed, a.fault_rate)
    for tick in range(a.ticks):
        for reading in sim.readings_at(tick):
            print(json.dumps(reading))
        if a.delay:
            time.sleep(a.delay)


if __name__ == "__main__":
    main()