"""One logger factory for every pipeline, script and job.

Defaults come from the environment (LOG_LEVEL, LOG_FORMAT, LOKI_URL), so a script
does not have to thread logging config through its own arguments —
`get_logger(__name__)` is the whole call in the common case.

Execution context (Slurm array task, Kubernetes pod) is added to every record,
which is what replaces the hand-rolled `log()` prefix helpers that each
dispatcher and worker used to carry.

Formats: "text" (default), "json", "logfmt", or your own %-style format string.
See docs/logging.md.
"""
import json
import logging
import os
import sys
from datetime import datetime, timezone

FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(context)s%(message)s"

# Attributes every LogRecord has; anything else came in through `extra=`.
_RECORD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "context", "context_fields"}


def _context_fields() -> dict:
    """Where this process is running — empty when local."""
    job = os.getenv("SLURM_JOB_ID")
    task = os.getenv("SLURM_ARRAY_TASK_ID")
    pod = os.getenv("HOSTNAME") if os.getenv("KUBERNETES_SERVICE_HOST") else None

    fields = {}
    if job:
        fields["job"] = f"{job}.{task}" if task else job
    if pod:
        fields["pod"] = pod
    return fields


def _context() -> str:
    """The context as a short prefix for the text format."""
    parts = [f"{k}={v}" for k, v in _context_fields().items()]
    return f"[{' '.join(parts)}] " if parts else ""


class _ContextFilter(logging.Filter):
    """Adds the context and the static fields to each record."""

    def __init__(self, static=None):
        super().__init__()
        self.context = _context()  # resolved once; it cannot change mid-process
        self.context_fields = _context_fields()
        self.static = dict(static or {})

    def filter(self, record):
        record.context = self.context
        record.context_fields = self.context_fields
        for key, value in self.static.items():
            if not hasattr(record, key):  # a per-call extra= wins
                setattr(record, key, value)
        return True


def _event(formatter: logging.Formatter, record: logging.LogRecord) -> dict:
    """The record as a flat dict, in a stable key order."""
    event = {
        "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
        "level": record.levelname,
        "logger": record.name,
        "message": record.getMessage(),
        **getattr(record, "context_fields", {}),
    }
    for key, value in vars(record).items():
        if key not in _RECORD_ATTRS and key not in event:
            event[key] = value
    if record.exc_info:
        event["exception"] = formatter.formatException(record.exc_info)
    return event


class JsonFormatter(logging.Formatter):
    """One JSON object per line."""

    def format(self, record):
        return json.dumps(_event(self, record), default=str, ensure_ascii=False)


class LogfmtFormatter(logging.Formatter):
    """`key=value` pairs on one line; values with spaces, quotes or `=` are quoted."""

    @staticmethod
    def _value(value) -> str:
        text = str(value)
        if text == "" or any(c in text for c in ' "=\n\r\t\\'):
            return json.dumps(text, ensure_ascii=False)
        return text

    def format(self, record):
        return " ".join(f"{k}={self._value(v)}" for k, v in _event(self, record).items())


def make_formatter(fmt: str = "text") -> logging.Formatter:
    """Formatter for "text", "json", "logfmt" or a %-style format string."""
    if fmt == "text":
        return logging.Formatter(FORMAT)
    if fmt == "json":
        return JsonFormatter()
    if fmt == "logfmt":
        return LogfmtFormatter()
    if "%(" in fmt:
        return logging.Formatter(fmt)
    raise ValueError(f"unknown log format {fmt!r}; use 'text', 'json', 'logfmt' or a '%(...)s' string")


def get_logger(name: str, level: str = None, loki_url: str = None, *,
               fmt: str = None, fields: dict = None):
    """Configured logger. `level`, `fmt` and `loki_url` default to LOG_LEVEL,
    LOG_FORMAT and LOKI_URL.

    `fields` are added to every record (run id, tile, worker index). They show up
    in "json" and "logfmt", and in a custom format that names them.

    Calling this twice with the same name is safe — handlers are attached once.
    Passing `fmt` or `fields` again updates the existing logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))

    chosen = fmt or os.getenv("LOG_FORMAT") or "text"
    formatter = make_formatter(chosen)  # fail before touching the logger

    context = next((f for f in logger.filters if isinstance(f, _ContextFilter)), None)
    if logger.handlers:
        if context is not None:
            context.static.update(fields or {})
        if fmt:
            for handler in logger.handlers:
                handler.setFormatter(formatter)
        return logger

    logger.addFilter(_ContextFilter(fields))

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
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
        loki = LokiHandler(
            url=f"{loki_url}/loki/api/v1/push",
            tags={"app": "teglie-pipelines", "component": name.split(".")[-1]},
            version="1",
        )
        if chosen != "text":  # the default keeps sending the bare message
            loki.setFormatter(formatter)
        logger.addHandler(loki)

    return logger
