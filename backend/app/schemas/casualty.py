"""
Request/response schemas.

Field bounds below are PHYSICAL plausibility limits (what a human body can
register on a sensor), not clinical normal ranges -- e.g. spo2 can validly
be 40 in a dying patient, so the bound is wide. This is the same
distinction Phase 1's EDA drew between "out of range" and "clinically
concerning" -- Pydantic's job here is to catch garbage sensor data
(negative heart rate, 150% SpO2), not to make a clinical judgment.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class VitalsIn(BaseModel):
    heart_rate: float = Field(..., ge=0, le=300, description="beats per minute")
    temperature_c: float = Field(..., ge=25, le=45)
    systolic_bp: float = Field(..., ge=0, le=300)
    diastolic_bp: float = Field(..., ge=0, le=250)
    respiratory_rate: float = Field(..., ge=0, le=80)
    spo2: float = Field(..., ge=0, le=100)


class CasualtyRegisterIn(BaseModel):
    age: int = Field(..., ge=0, le=120)
    avpu: Literal["A", "V", "P", "U"] = Field(
        ..., description="Alert / Voice / Pain / Unresponsive"
    )
    bleeding_indicator: Literal["none", "mild", "severe"]
    injury_type: Literal[
        "gunshot_wound", "blast_trauma", "shrapnel", "fracture", "burn", "other"
    ]
    vitals: VitalsIn


class ContributingFactor(BaseModel):
    factor: str
    contribution: float


class AssessmentOut(BaseModel):
    casualty_id: str
    severity_score: float = Field(..., description="Model estimate, 0-100. NOT a diagnosis.")
    triage_category: Literal["GREEN", "YELLOW", "RED", "BLACK"] = Field(
        ..., description="Rule-based category. Never derived from the ML model's output."
    )
    contributing_factors: list[ContributingFactor]
    last_updated: str


class CasualtyOut(BaseModel):
    casualty_id: str
    age: int
    avpu: str
    bleeding_indicator: str
    injury_type: str
    latest_vitals: VitalsIn
    assessment: AssessmentOut
