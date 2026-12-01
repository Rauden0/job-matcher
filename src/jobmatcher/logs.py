import atexit
import copy
import json
import logging
import queue
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from logging.handlers import QueueHandler, QueueListener
from typing import Literal, TextIO

from jobmatcher.observability import request_id_var

LogFormat = Literal["text", "json"]

_NOISY_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "aio_pika")
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error")
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "request_id"}

# C0 controls but tab, DEL, C1 controls and the Unicode line and paragraph separators.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029]")

_lock = threading.Lock()
_listener: QueueListener | None = None
_atexit_registered = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _escaped(text: str) -> str:
    return _CONTROL_RE.sub(lambda match: match[0].encode("unicode_escape").decode(), text)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = getattr(record, "request_id", "-")
        if request_id != "-":
            entry["request_id"] = request_id
        entry.update({k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS})
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """One line per message, whatever a request path or a crawled string puts into it; the
    lines of a traceback are indented, so none of them can pass for a record."""

    def __init__(self) -> None:
        super().__init__("%(levelname)s %(name)s [%(request_id)s]: %(message)s")

    def formatMessage(self, record: logging.LogRecord) -> str:
        return _escaped(super().formatMessage(record))

    def format(self, record: logging.LogRecord) -> str:
        message, *traceback = super().format(record).split("\n")
        return "\n".join([message, *(f"  {_escaped(line)}" for line in traceback)])


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get() or "-"
        return True


class ContextQueueHandler(QueueHandler):
    """Hands records to the listener thread. `prepare` runs in the thread that logged, which
    is the only one whose contextvars (request id) are the request's, so it reads them and
    renders the message there; the listener only formats and writes."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        prepared = copy.copy(record)
        prepared.request_id = request_id_var.get() or "-"
        prepared.msg = record.getMessage()
        prepared.args = None
        return prepared


def configure_logging(
    level: str = "INFO", fmt: LogFormat = "text", stream: TextIO | None = None
) -> None:
    """Routes every record through a queue to one listener thread that owns the stream handler;
    safe to call again, which replaces the previous listener."""
    global _listener, _atexit_registered
    stop_logging()
    handler = logging.StreamHandler(stream)
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    records: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
    listener = QueueListener(records, handler)
    root = logging.getLogger()
    root.handlers[:] = [ContextQueueHandler(records)]
    root.setLevel(level)
    for name in _UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    # uvicorn logs an access line, with the client address and the query string (OAuth codes,
    # searches), whenever this logger has a handler to reach, even after --no-access-log once
    # it propagates again. The API logs its own line with the path only.
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    quiet_pypdf()
    with _lock:
        listener.start()
        _listener = listener
        if not _atexit_registered:
            atexit.register(stop_logging)
            _atexit_registered = True


def stop_logging() -> None:
    """Writes what is still queued and joins the listener thread; records logged afterwards go
    to the stream handler directly. Idempotent, so shutdown paths can all call it."""
    global _listener
    with _lock:
        listener, _listener = _listener, None
    if listener is None:
        return
    listener.stop()
    root = logging.getLogger()
    root.handlers[:] = [h for h in root.handlers if not isinstance(h, ContextQueueHandler)]
    root.handlers.extend(listener.handlers)


@contextmanager
def logging_scope(level: str, fmt: LogFormat) -> Iterator[None]:
    configure_logging(level, fmt)
    try:
        yield
    finally:
        stop_logging()


def quiet_pypdf() -> None:
    """pypdf logs a warning for each damaged object it works around, tens of thousands for one
    crafted upload, so only its errors are logged; called wherever pypdf runs."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)
