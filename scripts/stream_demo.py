"""Stream simulated vitals into the running API (live demo).

Run from the project root, with the backend already running:
    python scripts/stream_demo.py --casualties 20 --ticks 30 --delay 2
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # for sensor_simulator
sys.path.insert(0, str(ROOT / "ml"))   # simulator imports validation from ml/

import httpx  # noqa: E402

from sensor_simulator.simulator import CasualtySimulator  # noqa: E402


def to_json_safe(reading: dict) -> dict:
    """NaN is not valid JSON, so send null instead. The API rejects it as a missing value."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in reading.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--casualties", type=int, default=20)
    p.add_argument("--ticks", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fault-rate", type=float, default=0.05)
    p.add_argument("--delay", type=float, default=2.0, help="seconds per tick")
    p.add_argument("--base", default="http://127.0.0.1:8000")
    a = p.parse_args()

    sim = CasualtySimulator(a.casualties, a.seed, a.fault_rate)

    with httpx.Client(base_url=a.base, timeout=30) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError:
            sys.exit("Backend not reachable. Start it first from the project root:\n"
                     "  python -m uvicorn backend.app.main:app --reload")

        print(f"Streaming {a.casualties} casualties, {a.ticks} ticks, seed {a.seed}\n")
        for tick in range(a.ticks):
            t0 = time.time()
            cats: Counter = Counter()
            rejected: list[str] = []

            for reading in sim.readings_at(tick):
                fault = reading.pop("fault")   # ground-truth label stays out of the API
                cid = reading["casualty_id"]
                resp = client.post(f"/casualties/{cid}/vitals", json=to_json_safe(reading))
                if resp.status_code == 200:
                    cats[resp.json()["rule_assessment"]["triage_category"]] += 1
                else:
                    rejected.append(f"{cid}[{fault or resp.status_code}]")

            line = (f"tick {tick + 1:>2}/{a.ticks}  RED {cats['RED']:>2}  "
                    f"YELLOW {cats['YELLOW']:>2}  GREEN {cats['GREEN']:>2}  "
                    f"BLACK {cats['BLACK']:>2}  rejected {len(rejected)}")
            if rejected:
                line += "  -> " + ", ".join(rejected)
            print(line)
            time.sleep(max(0.0, a.delay - (time.time() - t0)))

    print("\nDone.")


if __name__ == "__main__":
    main()