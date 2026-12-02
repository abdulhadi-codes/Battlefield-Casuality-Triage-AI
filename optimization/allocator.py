"""Greedy resource allocator. Consumes triage output; never changes score or category."""
from __future__ import annotations

CATEGORY_RANK = {"RED": 0, "YELLOW": 1, "GREEN": 2}  # BLACK is never auto-allocated


def requirements(c: dict) -> dict[str, int]:
    """Prototype resource needs from category and vitals (a simulation assumption, not clinical)."""
    need = {"bed": 1}
    if c["triage_category"] == "RED":
        need["trauma_team"] = 1
    if c["spo2"] <= 93:
        need["oxygen"] = 1
    if c.get("bleeding_indicator") == "severe":
        need["blood"] = 1
        need["operating_room"] = 1
    return need


def allocate(casualties: list[dict], available: dict[str, int]) -> dict:
    left = dict(available)
    allocated, deferred, medic_decision = [], [], []

    # BLACK: expectant-category calls stay with the medic, not the algorithm
    queue = []
    for c in casualties:
        if c["triage_category"] == "BLACK":
            medic_decision.append(c["casualty_id"])
        else:
            queue.append(c)

    queue.sort(key=lambda c: (CATEGORY_RANK[c["triage_category"]], -c["severity_score"]))

    for c in queue:
        need = requirements(c)
        short = [r for r, n in need.items() if left.get(r, 0) < n]
        if short:
            deferred.append({"casualty_id": c["casualty_id"], "missing": short})
            continue
        for r, n in need.items():
            left[r] -= n
        allocated.append({"casualty_id": c["casualty_id"], "category": c["triage_category"],
                          "severity_score": c["severity_score"], "resources": need,
                          "needs_review": c.get("needs_review", False)})

    return {"label": "AI-assisted priority suggestion; the medic decides",
            "allocated": allocated, "deferred": deferred,
            "medic_decision_required": medic_decision, "remaining": left}


if __name__ == "__main__":
    demo = [
        {"casualty_id": "C102", "triage_category": "RED", "severity_score": 72, "spo2": 88, "bleeding_indicator": "mild"},
        {"casualty_id": "C310", "triage_category": "RED", "severity_score": 15, "spo2": 90, "bleeding_indicator": "none"},
        {"casualty_id": "C205", "triage_category": "YELLOW", "severity_score": 35, "spo2": 93, "bleeding_indicator": "mild"},
        {"casualty_id": "C001", "triage_category": "GREEN", "severity_score": 0, "spo2": 98, "bleeding_indicator": "none"},
        {"casualty_id": "C404", "triage_category": "BLACK", "severity_score": 90, "spo2": 85, "bleeding_indicator": "severe"},
    ]
    import json
    print(json.dumps(allocate(demo, {"bed": 3, "trauma_team": 1, "oxygen": 2, "blood": 1, "operating_room": 1}), indent=2))