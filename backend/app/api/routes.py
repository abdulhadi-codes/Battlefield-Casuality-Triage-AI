from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.vitals import EXAMPLE_VITALS, ValidationErrorResponse
from backend.app.services.store import CasualtyStore
from backend.app.services.triage_service import TriageService
from optimization.allocator import allocate

router = APIRouter()

PRIORITY_LABEL = "AI-assisted priority suggestion; the medic decides"


class ResourcesIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bed: int = Field(ge=0)
    trauma_team: int = Field(ge=0)
    oxygen: int = Field(ge=0)
    blood: int = Field(ge=0)
    operating_room: int = Field(ge=0)


def get_triage(request: Request) -> TriageService:
    return request.app.state.triage


def get_store(request: Request) -> CasualtyStore:
    return request.app.state.store


@router.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "triage")}


# Plain `def` (not async): the model is CPU-bound, so FastAPI runs it in a worker thread.
@router.post(
    "/casualties/{casualty_id}/vitals",
    responses={422: {"model": ValidationErrorResponse}},
    summary="Submit one vitals reading and get the triage explanation",
)
def post_vitals(
    casualty_id: str,
    payload: dict = Body(..., examples=[EXAMPLE_VITALS]),
    triage: TriageService = Depends(get_triage),
    store: CasualtyStore = Depends(get_store),
) -> dict:
    body_id = payload.get("casualty_id")
    if body_id is not None and body_id != casualty_id:
        raise HTTPException(
            status_code=400,
            detail=f"casualty_id in body ({body_id!r}) does not match URL ({casualty_id!r})",
        )
    result = triage.assess({**payload, "casualty_id": casualty_id})
    store.upsert(casualty_id, payload, result)   # only valid readings reach here
    return result


@router.get("/casualties", summary="Latest triage summary for every casualty")
def list_casualties(store: CasualtyStore = Depends(get_store)) -> list[dict]:
    return store.list()


@router.get("/casualties/{casualty_id}", summary="Full latest assessment plus score history")
def get_casualty(casualty_id: str, store: CasualtyStore = Depends(get_store)) -> dict:
    rec = store.get(casualty_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"casualty {casualty_id!r} not found")
    return rec


@router.get("/triage/queue", summary="Casualties ranked by category, then severity")
def triage_queue(store: CasualtyStore = Depends(get_store)) -> dict:
    return {"label": PRIORITY_LABEL, "queue": store.queue()}


@router.get("/resources")
def get_resources(store: CasualtyStore = Depends(get_store)) -> dict:
    return store.resources


@router.put("/resources")
def set_resources(res: ResourcesIn, store: CasualtyStore = Depends(get_store)) -> dict:
    store.resources = res.model_dump()
    return store.resources


@router.post("/optimize", summary="Suggest a resource allocation (the medic decides)")
def optimize(store: CasualtyStore = Depends(get_store)) -> dict:
    return allocate(store.for_allocator(), store.resources)