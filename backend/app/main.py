"""FastAPI entry point.  Run from the project root:

    uvicorn backend.app.main:app --reload
Docs: http://127.0.0.1:8000/docs

"""
# main.py
from __future__ import annotations
from backend.app.services.store import CasualtyStore

from fastapi.middleware.cors import CORSMiddleware

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.api.routes import router
from backend.app.services.triage_service import TriageService
from validation import CasualtyValidationError


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.triage = TriageService()  # load the model once at startup, not per request
    app.state.store = CasualtyStore()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Battlefield Casualty Triage API", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(CasualtyValidationError)
    async def casualty_validation_handler(request: Request, exc: CasualtyValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": {"message": "invalid casualty vitals", "errors": str(exc).split("; ")}},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app


app = create_app()