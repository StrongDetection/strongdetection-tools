"""One logger factory for every pipeline, script and job.

Defaults come from the environment (LOG_LEVEL, LOKI_URL), so a script does not
have to thread logging config through its own arguments — `get_logger(__name__)`
is the whole call in the common case.

Execution context (Slurm array task, Kubernetes pod) is injected into every
record, which is what replaces the hand-rolled `log()` prefix helpers that each
dispatcher and worker used to carry.
"""
import logging
import os
import sys

FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(context)s%(message)s"


def _context() -> str:
    """Where this process is running, as a short prefix — empty when local."""
    job = os.getenv("SLURM_JOB_ID")
    task = os.getenv("SLURM_ARRAY_TASK_ID")
    pod = os.getenv("HOSTNAME") if os.getenv("KUBERNETES_SERVICE_HOST") else None

    parts = []
    if job:
        parts.append(f"job={job}" + (f".{task}" if task else ""))
    if pod:
        parts.append(f"pod={pod}")
    return f"[{' '.join(parts)}] " if parts else ""


class _ContextFilter(logging.Filter):
    """Adds the `context` field the formatter expects."""

    def __init__(self):
        super().__init__()
        self.context = _context()  # resolved once; it cannot change mid-process

    def filter(self, record):
        record.context = self.context
        return True


def get_logger(name: str, level: str = None, loki_url: str = None):
    """Configured logger. `level` and `loki_url` default to LOG_LEVEL / LOKI_URL.

    Calling this twice with the same name is safe — handlers are attached once.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))

    if logger.handlers:
        return logger

    logger.addFilter(_ContextFilter())

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)

    loki_url = loki_url or os.getenv("LOKI_URL")
    if loki_url:
        try:
            from logging_loki import LokiHandler
        except ImportError as exc:
            raise ImportError(
                "loki_url requires the 'loki' extra: "
                "pip install 'strongdetection-tools[loki]'"
            ) from exc
        logger.addHandler(
            LokiHandler(
                url=f"{loki_url}/loki/api/v1/push",
                tags={"app": "teglie-pipelines", "component": name.split(".")[-1]},
                version="1",
            )
        )

    return logger
