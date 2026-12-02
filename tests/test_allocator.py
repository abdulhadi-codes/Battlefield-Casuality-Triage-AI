from optimization.allocator import allocate

def cas(cid, cat, score, spo2=98, bleed="none"):
    return {"casualty_id": cid, "triage_category": cat, "severity_score": score,
            "spo2": spo2, "bleeding_indicator": bleed}

FULL = {"bed": 10, "trauma_team": 5, "oxygen": 10, "blood": 5, "operating_room": 3}


def test_sufficient_resources_allocates_everyone():
    out = allocate([cas("A", "RED", 80, 88), cas("B", "GREEN", 5)], FULL)
    assert len(out["allocated"]) == 2 and out["deferred"] == []


def test_insufficient_resources_defers_lower_priority():
    out = allocate([cas("A", "RED", 80), cas("B", "RED", 60)],
                   {"bed": 5, "trauma_team": 1, "oxygen": 5, "blood": 0, "operating_room": 0})
    assert out["allocated"][0]["casualty_id"] == "A"
    assert out["deferred"][0] == {"casualty_id": "B", "missing": ["trauma_team"]}


def test_red_ranked_before_yellow_even_with_lower_score():
    out = allocate([cas("Y", "YELLOW", 90), cas("R", "RED", 10)], FULL)
    assert [a["casualty_id"] for a in out["allocated"]] == ["R", "Y"]


def test_black_is_left_to_the_medic():
    out = allocate([cas("K", "BLACK", 95, 80, "severe")], FULL)
    assert out["medic_decision_required"] == ["K"] and out["allocated"] == []


def test_resources_never_go_negative():
    out = allocate([cas(f"C{i}", "RED", 50 + i, 88) for i in range(10)],
                   {"bed": 3, "trauma_team": 2, "oxygen": 2, "blood": 0, "operating_room": 0})
    assert all(v >= 0 for v in out["remaining"].values())