from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response, status

from server.errors import InputTooLargeError, QueueFullError, WorkerUnavailableError
from server.fit_service.fit_service import FitService
from server.fit_service.schemas import FitRequest
from server.job.schemas import Job, JobCreated
from server.schemas import ErrorResponse, HealthStatus


# ---- dependencies --------------------------------------------------------------

def get_fit_service(request: Request) -> FitService:
    return request.app.state.fit_service


FitServiceDep = Annotated[FitService, Depends(get_fit_service)]
JobIdPath = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$", description="ID returned by POST /v1/fits")]


# ---- fits ----------------------------------------------------------------------

fits_router = APIRouter(prefix="/v1/fits", tags=["fits"])


@fits_router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobCreated,
    responses={
        422: {"description": "Invalid input"},
        503: {"model": ErrorResponse, "description": "Queue full or worker not running"},
    },
)
def create_fit(body: FitRequest, request: Request, response: Response, service: FitServiceDep) -> JobCreated:
    """Queue a new fit. Poll the URL in the `Location` header for the result."""
    try:
        job = service.submit(body)
    except InputTooLargeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except QueueFullError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Too many unfinished jobs, retry later",
            headers={"Retry-After": "30"},
        )
    except WorkerUnavailableError:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Fit worker is not running")

    response.headers["Location"] = str(request.url_for("get_fit", job_id=job.job_id))
    return JobCreated(job_id=job.job_id, state=job.state)


@fits_router.get(
    "/{job_id}",
    response_model=Job,
    responses={404: {"model": ErrorResponse, "description": "Unknown or expired job"}},
)
def get_fit(job_id: JobIdPath, service: FitServiceDep) -> Job:
    """Current state of a fit job. `result` is set once `state` is `done`."""
    job = service.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Unknown or expired job_id")
    return job


# ---- health --------------------------------------------------------------------

health_router = APIRouter(tags=["health"])


@health_router.get("/health", response_model=HealthStatus, responses={503: {"model": HealthStatus}})
def health(response: Response, service: FitServiceDep) -> HealthStatus:
    """Liveness: 503 if the fit worker process is dead (container should be restarted)."""
    if service.is_alive:
        return HealthStatus(status="ok")
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthStatus(status="unavailable")


@health_router.get("/ready", response_model=HealthStatus, responses={503: {"model": HealthStatus}})
def ready(response: Response, service: FitServiceDep) -> HealthStatus:
    """Readiness: 503 until the fit worker has finished starting up."""
    if service.is_ready:
        return HealthStatus(status="ok")
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthStatus(status="unavailable")
