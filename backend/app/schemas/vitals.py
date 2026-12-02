"""API-facing shapes. Validation rules live in ml/validation.py (single source of truth)."""
# vitals.py
from __future__ import annotations

from pydantic import BaseModel

EXAMPLE_VITALS = {
    "age": 30,
    "heart_rate": 128,
    "temperature_c": 37.2,
    "systolic_bp": 95,
    "diastolic_bp": 60,
    "respiratory_rate": 24,
    "spo2": 93,
    "avpu": "V",
    "bleeding_indicator": "mild",
    "injury_type": "blast_trauma",
}


class ValidationErrorDetail(BaseModel):
    message: str
    errors: list[str]


class ValidationErrorResponse(BaseModel):
    detail: ValidationErrorDetail