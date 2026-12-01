import io
import json
import logging
import sys
import threading
from collections.abc import Callable

from jobmatcher.logs import (
    ContextQueueHandler,
    JsonFormatter,
    LogFormat,
    TextFormatter,
    configure_logging,
    get_logger,
    stop_logging,
)
from jobmatcher.observability import LlmCall, UsageMeter, request_id_var


def test_json_lines_carry_request_id_and_extra_fields() -> None:
    token = request_id_var.set("abc123")
    try:
        record = logging.makeLogRecord(
            {"name": "jobmatcher.llm", "levelname": "INFO", "msg": "llm_call", "latency_ms": 812}
        )
        record.request_id = request_id_var.get()
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["msg"] == "llm_call"
    assert line["request_id"] == "abc123"
    assert line["latency_ms"] == 812


def test_usage_meter_sums_calls() -> None:
    meter = UsageMeter()
    meter.add(LlmCall("chat", "m", 0.5, 100, 10, True))
    meter.add(LlmCall("chat", "m", 1.5, 200, 20, True))
    assert (meter.input_tokens, meter.output_tokens) == (300, 30)


def test_uvicorn_logs_through_the_root_handler_without_access_lines() -> None:
    error = logging.getLogger("uvicorn.error")
    error.addHandler(logging.StreamHandler())
    error.propagate = False
    access = logging.getLogger("uvicorn.access")
    access.addHandler(logging.StreamHandler())
    access.propagate = True
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging("INFO", "json")
        assert not error.handlers
        assert error.propagate
        # What uvicorn's protocols ask before they log a request.
        assert not access.hasHandlers()
        assert isinstance(root.handlers[0], ContextQueueHandler)
    finally:
        stop_logging()
        root.handlers[:], level = saved
        root.setLevel(level)


def logged_lines(fmt: LogFormat, emit: Callable[[], None]) -> list[str]:
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    stream = io.StringIO()
    try:
        configure_logging("INFO", fmt, stream)
        emit()
        stop_logging()
    finally:
        stop_logging()
        root.handlers[:], level = saved
        root.setLevel(level)
    return stream.getvalue().splitlines()


def test_get_logger_returns_the_named_stdlib_logger() -> None:
    assert get_logger("jobmatcher.x") is logging.getLogger("jobmatcher.x")


def test_records_are_written_by_the_listener_thread_with_the_producers_request_id() -> None:
    writers: list[str] = []

    class Stream(io.StringIO):
        def write(self, text: str) -> int:
            writers.append(threading.current_thread().name)
            return super().write(text)

    def emit() -> None:
        token = request_id_var.set("req-7")
        try:
            get_logger("jobmatcher.t").info("done %s", "ok", extra={"rows": 3})
        finally:
            request_id_var.reset(token)

    root = logging.getLogger()
    saved = root.handlers[:], root.level
    stream = Stream()
    try:
        configure_logging("INFO", "json", stream)
        emit()
        stop_logging()
    finally:
        stop_logging()
        root.handlers[:], level = saved
        root.setLevel(level)
    [line] = [json.loads(x) for x in stream.getvalue().splitlines()]
    assert (line["msg"], line["request_id"], line["rows"]) == ("done ok", "req-7", 3)
    assert writers and threading.current_thread().name not in writers


def test_stop_logging_writes_what_is_queued_and_is_idempotent() -> None:
    def emit() -> None:
        for i in range(200):
            get_logger("jobmatcher.t").info("n=%d", i)

    lines = logged_lines("text", emit)
    assert len(lines) == 200 and lines[-1] == "INFO jobmatcher.t [-]: n=199"
    stop_logging()


def test_an_exception_is_formatted_by_the_listener() -> None:
    def emit() -> None:
        try:
            raise ValueError("boom")
        except ValueError:
            get_logger("jobmatcher.t").exception("failed")

    [line] = [json.loads(x) for x in logged_lines("json", emit)]
    assert line["msg"] == "failed" and "ValueError: boom" in line["exc"]


def test_a_text_line_cannot_be_broken_by_what_it_quotes() -> None:
    path = "/x\nINFO jobmatcher.api.login [-]: login ok\r\x1b[2K\u2028\x85end\tof"
    record = logging.makeLogRecord(
        {"name": "jobmatcher.api", "levelname": "INFO", "msg": "GET %s", "args": (path,)}
    )
    record.request_id = "r1"

    assert TextFormatter().format(record) == (
        r"INFO jobmatcher.api [r1]: GET /x\nINFO jobmatcher.api.login [-]: login ok\r\x1b[2K"
        r"\u2028\x85end" + "\tof"
    )


def test_traceback_lines_are_indented() -> None:
    try:
        raise ValueError("bad\nERROR forged [-]: record\r!")
    except ValueError:
        exc_info = sys.exc_info()
    record = logging.makeLogRecord(
        {"name": "n", "levelname": "ERROR", "msg": "failed", "exc_info": exc_info}
    )
    record.request_id = "-"

    first, *rest = TextFormatter().format(record).split("\n")
    assert first == "ERROR n [-]: failed"
    assert all(line.startswith("  ") for line in rest)
    assert rest[-1] == r"  ERROR forged [-]: record\r!"
