"""HTTP surface for the agent runtime."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentkit.config import get_settings
from agentkit.factory import build_runtime

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ApprovalRequest(BaseModel):
    run_id: str
    approved: bool
    note: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    import logging

    import structlog

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )
    settings = get_settings()
    app.state.settings = settings
    app.state.runtime = build_runtime(settings)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="agentkit",
        version="0.1.0",
        description=(
            "A tool-using agent with typed tools, an inspectable plan-act-observe "
            "trace, approval gates on side effects, and enforced budgets."
        ),
        lifespan=lifespan,
    )

    @app.get("/api/status", tags=["ops"])
    async def status() -> dict:
        settings = app.state.settings
        runtime = app.state.runtime
        return {
            "status": "ok",
            "provider": runtime.model.name,
            "tools": runtime.tools.names(),
            "budgets": {
                "max_steps": settings.max_steps,
                "max_tokens": settings.max_tokens,
                "max_seconds": settings.max_seconds,
            },
        }

    @app.post("/api/run", tags=["agent"])
    async def run(body: RunRequest) -> dict:
        result = await app.state.runtime.run(body.question)
        return result.to_dict()

    @app.post("/api/approve", tags=["agent"])
    async def approve(body: ApprovalRequest) -> dict:
        try:
            result = await app.state.runtime.resume(body.run_id, body.approved, body.note)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return result.to_dict()

    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(UI_DIR / "index.html")

    return app


app = create_app()
