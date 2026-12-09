import logging
import threading
import time
import uuid
from typing import Dict, Optional

from server.errors import QueueFullError
from server.fit_service.schemas import FitResponse
from server.job.schemas import FINISHED_STATES, Job, JobState

logger = logging.getLogger(__name__)


class Jobs:
    """
    Thread-safe in-memory job registry.
    Every access goes through the lock, and only copies leave the store,
    so callers never see a job while it is being modified.
    """

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, max_unfinished: int) -> Job:
        # limit check + insert under ONE lock: two requests cannot both pass the limit
        with self._lock:
            unfinished = sum(1 for j in self._jobs.values() if j.state not in FINISHED_STATES)
            if unfinished >= max_unfinished:
                raise QueueFullError(f"{unfinished} unfinished jobs (limit {max_unfinished})")
            job = Job(job_id=uuid.uuid4().hex, state=JobState.QUEUED, created_at=time.time())
            self._jobs[job.job_id] = job
            return job.model_copy()

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job is not None else None

    def mark_running(self, job_id: str) -> None:
        with self._lock:
            job = self._require(job_id)
            if job is not None:
                job.state = JobState.RUNNING
                job.started_at = time.time()

    def mark_done(self, job_id: str, result: FitResponse) -> None:
        with self._lock:
            job = self._require(job_id)
            if job is not None:
                job.state = JobState.DONE
                job.finished_at = time.time()
                job.result = result

    def mark_failed(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._require(job_id)
            if job is not None:
                job.state = JobState.FAILED
                job.finished_at = time.time()
                job.error = error

    def fail_unfinished(self, error: str) -> int:
        """Marks every queued/running job as failed (worker died, shutdown). Returns the count."""
        now = time.time()
        with self._lock:
            unfinished = [j for j in self._jobs.values() if j.state not in FINISHED_STATES]
            for job in unfinished:
                job.state, job.finished_at, job.error = JobState.FAILED, now, error
            return len(unfinished)

    def collect_finished(self, ttl_secs: float) -> int:
        """Deletes finished jobs older than ttl_secs so memory does not grow forever. Returns the count."""
        cutoff = time.time() - ttl_secs
        with self._lock:
            expired = [
                job_id for job_id, j in self._jobs.items()
                if j.state in FINISHED_STATES and j.finished_at is not None and j.finished_at < cutoff
            ]
            for job_id in expired:
                del self._jobs[job_id]
            return len(expired)

    def _require(self, job_id: str) -> Optional[Job]:
        # caller must hold self._lock
        job = self._jobs.get(job_id)
        if job is None:
            logger.warning("Update for unknown job %s ignored", job_id)
        return job
