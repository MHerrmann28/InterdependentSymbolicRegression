import logging.config

LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(processName)s] %(name)s: %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """
    Configures the "server" logger tree. Call once per process:
    in the API process (lifespan) and in every spawned process (fit_worker),
    because spawned processes do not inherit the logging configuration.
    """
    logging.config.dictConfig({
        "version": 1,
        # module loggers are created at import time, before this runs -> keep them enabled
        "disable_existing_loggers": False,
        "formatters": {
            "default": {"format": LOG_FORMAT},
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "default",
                "stream": "ext://sys.stderr",
            },
        },
        "loggers": {
            "server": {"level": level, "handlers": ["console"], "propagate": False},
        },
    })
