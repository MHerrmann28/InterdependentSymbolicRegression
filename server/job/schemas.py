from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from server.fit_service.schemas import FitResponse


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


FINISHED_STATES = frozenset({JobState.DONE, JobState.FAILED})


class JobCreated(BaseModel):
    job_id: str
    state: JobState


class Job(BaseModel):
    job_id: str
    state: JobState
    created_at: float = Field(description="Unix timestamp")
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[FitResponse] = None
    error: Optional[str] = None
