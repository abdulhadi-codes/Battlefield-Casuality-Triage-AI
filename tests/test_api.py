from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app.schemas.vitals import EXAMPLE_VITALS


RED = {"age": 30, "heart_rate": 128, "temperature_c": 37.2, "systolic_bp": 88,
       "diastolic_bp": 55, "respiratory_rate": 30, "spo2": 88, "avpu": "V",
       "bleeding_indicator": "mild", "injury_type": "gunshot_wound"}
GREEN = {"age": 28, "heart_rate": 75, "temperature_c": 36.8, "systolic_bp": 125,
         "diastolic_bp": 80, "respiratory_rate": 14, "spo2": 98, "avpu": "A",
         "bleeding_indicator": "none", "injury_type": "fracture"}


def test_full_flow():
    with TestClient(app) as c:          # `with` runs lifespan (loads model, creates store)
        assert c.get("/health").json()["status"] == "ok"
        assert c.post("/casualties/C102/vitals", json=RED).status_code == 200
        assert c.post("/casualties/C001/vitals", json=GREEN).status_code == 200

        assert len(c.get("/casualties").json()) == 2
        queue = c.get("/triage/queue").json()["queue"]
        assert [q["casualty_id"] for q in queue] == ["C102", "C001"]
        assert c.get("/casualties/C102").json()["assessment"]["rule_assessment"]["triage_category"] == "RED"

        out = c.post("/optimize").json()
        assert [a["casualty_id"] for a in out["allocated"]] == ["C102", "C001"]


def test_unknown_casualty_404_and_bad_vitals_422():
    with TestClient(app) as c:
        assert c.get("/casualties/NOPE").status_code == 404
        assert c.post("/casualties/C9/vitals", json={**RED, "spo2": 150}).status_code == 422


def test_resources_update_and_validation():
    with TestClient(app) as c:
        new = {"bed": 1, "trauma_team": 0, "oxygen": 0, "blood": 0, "operating_room": 0}
        assert c.put("/resources", json=new).json() == new
        assert c.put("/resources", json={**new, "bed": -1}).status_code == 422

def test_docs_example_is_valid():
    with TestClient(app) as c:
        assert c.post("/casualties/C101/vitals", json=EXAMPLE_VITALS).status_code == 200