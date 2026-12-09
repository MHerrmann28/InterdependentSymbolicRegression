import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    """
    Immutable service configuration, read once from environment variables:

        ISR_MAX_QUEUED_JOBS       max. unfinished (queued + running) jobs
        ISR_MAX_POINTS            max. points per series
        ISR_JOB_TTL_SECS          how long finished jobs are kept
        ISR_SHUTDOWN_TIMEOUT_SECS how long to wait for the worker on shutdown
        ISR_HYDRA_OVERRIDES       space-separated Hydra overrides, e.g. "termination.max_time=300"
        ISR_LOG_LEVEL             DEBUG, INFO, WARNING, ...
    """
    max_queued_jobs: int = 20
    max_points: int = 10_000
    job_ttl_secs: int = 3600
    shutdown_timeout_secs: int = 30
    hydra_overrides: tuple = ()
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            max_queued_jobs=_env_int("ISR_MAX_QUEUED_JOBS", cls.max_queued_jobs),
            max_points=_env_int("ISR_MAX_POINTS", cls.max_points),
            job_ttl_secs=_env_int("ISR_JOB_TTL_SECS", cls.job_ttl_secs),
            shutdown_timeout_secs=_env_int("ISR_SHUTDOWN_TIMEOUT_SECS", cls.shutdown_timeout_secs),
            hydra_overrides=tuple(os.getenv("ISR_HYDRA_OVERRIDES", "").split()),
            log_level=os.getenv("ISR_LOG_LEVEL", cls.log_level).strip().upper() or cls.log_level,
        )
