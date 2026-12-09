import logging
import multiprocessing as mp
import queue
import threading
import time
from typing import Optional

from server.errors import InputTooLargeError, WorkerUnavailableError
from server.fit_service.fit_worker import fit_worker
from server.fit_service.protocol import READY_MESSAGE_ID
from server.fit_service.schemas import FitRequest, FitResponse
from server.fit_service.settings import Settings
from server.job.job import Jobs
from server.job.schemas import Job, JobState

logger = logging.getLogger(__name__)

_POLL_INTERVAL_SECS = 1.0
_PURGE_INTERVAL_SECS = 60.0


def _summarize_error(traceback_text, max_len: int = 300) -> str:
    """Last line of a traceback, e.g. 'ValueError: bad input'. The full text stays in the worker log."""
    lines = [line for line in str(traceback_text).strip().splitlines() if line.strip()]
    summary = lines[-1] if lines else "unknown error"
    return summary[:max_len]


class FitService:
    """
    The only component the routes talk to. Hides processes, queues and threads.

        routes --submit()--> job_q --> fit_worker process --> done_q --> collector thread --> Jobs
    """

    def __init__(self, settings: Settings, jobs: Jobs) -> None:
        self._settings = settings
        self._jobs = jobs
        self._ctx = mp.get_context("spawn")
        self._job_q = self._ctx.Queue()
        self._done_q = self._ctx.Queue()
        self._proc: Optional[mp.process.BaseProcess] = None
        self._collector: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stopped = threading.Event()

    # ---- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        self._proc = self._ctx.Process(
            target=fit_worker,
            args=(self._job_q, self._done_q, self._settings.hydra_overrides, self._settings.log_level),
            name="fit_worker",
            daemon=False,  # must be non-daemon: it starts the NN server processes itself
        )
        self._proc.start()

        self._collector = threading.Thread(
            target=self._collect_loop,
            name="collector_thread",
            daemon=True,
        )
        self._collector.start()
        logger.info("Fit worker started (pid %s), loading models ...", self._proc.pid)

    def stop(self) -> None:
        self._stopped.set()
        proc = self._proc
        if proc is not None and proc.is_alive():
            self._job_q.put(None)  # poison pill: worker exits after its current job
            proc.join(timeout=self._settings.shutdown_timeout_secs)
            if proc.is_alive():
                logger.warning("Fit worker did not stop within %ss, terminating it",
                               self._settings.shutdown_timeout_secs)
                proc.terminate()
                proc.join(timeout=5)

        if self._collector is not None:
            self._collector.join(timeout=5)

        failed = self._jobs.fail_unfinished("server shut down")
        if failed:
            logger.info("Marked %d unfinished job(s) as failed on shutdown", failed)

    # ---- state -----------------------------------------------------------------

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def is_ready(self) -> bool:
        return self.is_alive and self._ready.is_set()

    # ---- operations used by the routes -----------------------------------------

    def submit(self, req: FitRequest) -> Job:
        if not self.is_alive:
            raise WorkerUnavailableError("fit worker is not running")
        for name in ("points_ind", "points_dep"):
            n = len(getattr(req, name)[0])
            if n > self._settings.max_points:
                raise InputTooLargeError(f"{name} has {n} points (limit {self._settings.max_points})")

        job = self._jobs.create(self._settings.max_queued_jobs)
        # register first, then enqueue: the worker can never report an unknown job
        self._job_q.put((job.job_id, req.points_ind, req.points_dep))
        logger.info("Job %s queued", job.job_id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    # ---- collector thread ------------------------------------------------------

    def _collect_loop(self) -> None:
        last_purge = time.monotonic()
        while not self._stopped.is_set():
            try:
                msg = self._done_q.get(timeout=_POLL_INTERVAL_SECS)
            except queue.Empty:
                msg = None

            if msg is not None:
                # one bad message must never kill this thread, otherwise all jobs hang forever
                try:
                    self._handle_msg(*msg)
                except Exception:
                    logger.exception("Could not handle worker message %r", msg)
            elif not self.is_alive and not self._stopped.is_set():
                self._ready.clear()
                failed = self._jobs.fail_unfinished("fit worker process died")
                logger.error("Fit worker died unexpectedly (exit code %s); %d job(s) marked failed",
                             self._proc.exitcode if self._proc else None, failed)
                return  # nothing will arrive any more; /health now reports 503

            now = time.monotonic()
            if now - last_purge >= _PURGE_INTERVAL_SECS:
                purged = self._jobs.collect_finished(self._settings.job_ttl_secs)
                if purged:
                    logger.info("Removed %d expired job(s)", purged)
                last_purge = now

    def _handle_msg(self, job_id: str, job_state: str, payload) -> None:
        if job_id == READY_MESSAGE_ID:
            self._ready.set()
            logger.info("Fit worker ready")
        elif job_state == JobState.RUNNING.value:
            self._jobs.mark_running(job_id)
            logger.info("Job %s running", job_id)
        elif job_state == JobState.DONE.value:
            self._jobs.mark_done(job_id, FitResponse.model_validate(payload))
            logger.info("Job %s done", job_id)
        elif job_state == JobState.FAILED.value:
            summary = _summarize_error(payload)
            self._jobs.mark_failed(job_id, summary)
            logger.error("Job %s failed: %s", job_id, summary)
        else:
            logger.warning("Unknown state %r for job %s", job_state, job_id)
