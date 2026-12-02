"""Post 5 simulated casualties to the running API."""
import httpx

BASE = "http://127.0.0.1:8000"
base = {"temperature_c": 37.0, "diastolic_bp": 70}
CASES = {
    "C001": dict(age=28, heart_rate=75, systolic_bp=125, respiratory_rate=14, spo2=98,
                 avpu="A", bleeding_indicator="none", injury_type="fracture"),
    "C205": dict(age=35, heart_rate=105, systolic_bp=105, respiratory_rate=22, spo2=93,
                 avpu="A", bleeding_indicator="mild", injury_type="shrapnel"),
    "C102": dict(age=30, heart_rate=128, systolic_bp=88, diastolic_bp=55, respiratory_rate=30,
                 spo2=88, avpu="V", bleeding_indicator="mild", injury_type="gunshot_wound"),
    "C310": dict(age=41, heart_rate=80, systolic_bp=120, respiratory_rate=16, spo2=90,
                 avpu="A", bleeding_indicator="none", injury_type="burn"),
    "C404": dict(age=33, heart_rate=140, systolic_bp=80, diastolic_bp=50, respiratory_rate=32,
                 spo2=85, avpu="U", bleeding_indicator="severe", injury_type="blast_trauma"),
}
for cid, vitals in CASES.items():
    r = httpx.post(f"{BASE}/casualties/{cid}/vitals", json={**base, **vitals}, timeout=30)
    print(cid, r.status_code, r.json().get("rule_assessment", {}).get("triage_category"))