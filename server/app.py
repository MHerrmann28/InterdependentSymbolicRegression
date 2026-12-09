"""
HTTP API for Interdependent Symbolic Regression (ISR).

    POST /v1/fits           -> 202 + job_id, job is queued
    GET  /v1/fits/{job_id}  -> current state of the job (and result when done)
    GET  /health            -> liveness:  is the fit worker process alive?
    GET  /ready             -> readiness: has the fit worker finished starting up?

Run from the repo root with exactly ONE uvicorn worker (job state lives in memory):
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1
"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from server.fit_service.fit_service import FitService
from server.fit_service.settings import Settings
from server.job.job import Jobs
from server.logging_config import configure_logging
from server.routes import fits_router, health_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    logger.info("Starting ISR API with %s", settings)

    service = FitService(settings, Jobs())
    service.start()
    app.state.fit_service = service
    try:
        yield
    finally:
        # stop() blocks (joins the worker process): run it off the event loop
        await asyncio.to_thread(service.stop)
        logger.info("ISR API stopped")


def create_app() -> FastAPI:
    app = FastAPI(
        title="ISR API",
        version="1.0.0",
        description="Interdependent Symbolic Regression: asynchronous fit jobs.",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(fits_router)
    return app


app = create_app()
