"""SQLite-backed casualty store (Phase E). Same interface as the in-memory version."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[3]  # project root
DEFAULT_RESOURCES = {"bed": 5, "trauma_team": 2, "oxygen": 3, "blood": 2, "operating_room": 1}
CATEGORY_RANK = {"RED": 0, "YELLOW": 1, "GREEN": 2, "BLACK": 3}

SCHEMA = """
CREATE TABLE IF NOT EXISTS casualties (
    casualty_id TEXT PRIMARY KEY,
    latest_input TEXT NOT NULL,
    assessment TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    casualty_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    severity_score REAL NOT NULL,
    triage_category TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS resources (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
"""


class CasualtyStore:
    def __init__(self, db_path: str | None = None) -> None:
        path = db_path or os.environ.get("TRIAGE_DB") or str(ROOT / "data" / "triage.db")
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()  # post_vitals runs in worker threads
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(SCHEMA)
            if self._db.execute("SELECT COUNT(*) FROM resources").fetchone()[0] == 0:
                self._db.executemany("INSERT INTO resources VALUES (?, ?)", DEFAULT_RESOURCES.items())
            self._db.commit()

    # ---- resources (property so routes can keep doing store.resources = {...}) ----
    @property
    def resources(self) -> dict[str, int]:
        with self._lock:
            return {r["key"]: r["value"] for r in self._db.execute("SELECT key, value FROM resources")}

    @resources.setter
    def resources(self, values: dict[str, int]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO resources VALUES (?, ?)", values.items())
            self._db.commit()

    # ---- casualties ----
    def upsert(self, casualty_id: str, vitals: dict, assessment: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO casualties VALUES (?, ?, ?, ?)",
                (casualty_id, json.dumps(vitals), json.dumps(assessment), now),
            )
            self._db.execute(
                "INSERT INTO history (casualty_id, timestamp, severity_score, triage_category) "
                "VALUES (?, ?, ?, ?)",
                (casualty_id, vitals.get("timestamp") or now,
                 assessment["ml_estimate"]["severity_score"],
                 assessment["rule_assessment"]["triage_category"]),
            )
            self._db.commit()

    def _load(self, row: sqlite3.Row) -> dict:
        hist = self._db.execute(
            "SELECT timestamp, severity_score, triage_category FROM history "
            "WHERE casualty_id = ? ORDER BY id DESC LIMIT 50", (row["casualty_id"],)
        ).fetchall()
        return {
            "casualty_id": row["casualty_id"],
            "latest_input": json.loads(row["latest_input"]),
            "assessment": json.loads(row["assessment"]),
            "updated_at": row["updated_at"],
            "history": [dict(h) for h in reversed(hist)],
        }

    @staticmethod
    def summary(rec: dict) -> dict:
        a, v = rec["assessment"], rec["latest_input"]
        return {
            "casualty_id": rec["casualty_id"],
            "triage_category": a["rule_assessment"]["triage_category"],
            "severity_score": a["ml_estimate"]["severity_score"],
            "needs_review": a["needs_review"],
            "spo2": v.get("spo2"),
            "heart_rate": v.get("heart_rate"),
            "updated_at": rec["updated_at"],
        }

    def _all(self) -> list[dict]:
        with self._lock:
            return [self._load(r) for r in self._db.execute("SELECT * FROM casualties")]

    def list(self) -> list[dict]:
        return [self.summary(r) for r in self._all()]

    def get(self, casualty_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM casualties WHERE casualty_id = ?", (casualty_id,)).fetchone()
            return self._load(row) if row else None

    def queue(self) -> list[dict]:
        rows = self.list()
        rows.sort(key=lambda r: (CATEGORY_RANK[r["triage_category"]], -r["severity_score"]))
        return rows

    def for_allocator(self) -> list[dict]:
        return [{
            "casualty_id": r["casualty_id"],
            "triage_category": r["assessment"]["rule_assessment"]["triage_category"],
            "severity_score": r["assessment"]["ml_estimate"]["severity_score"],
            "spo2": r["latest_input"]["spo2"],
            "bleeding_indicator": r["latest_input"]["bleeding_indicator"],
            "needs_review": r["assessment"]["needs_review"],
        } for r in self._all()]