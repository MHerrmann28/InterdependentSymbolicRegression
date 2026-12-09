class QueueFullError(Exception):
    """Too many unfinished jobs."""


class InputTooLargeError(Exception):
    """A point series exceeds the configured maximum."""


class WorkerUnavailableError(Exception):
    """The fit worker process is not running."""