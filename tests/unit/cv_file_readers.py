import logging
import os
import sys
import time

from jobmatcher.cv.files import ExtractedCv, extract

if sys.platform != "win32":
    import resource


LOGGED = b"logged:"


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.levels: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.levels.append(record.levelname)


def logged(data: bytes) -> ExtractedCv:
    """Reads the file and reports, as its text, the records that reached a root handler."""
    records = _Records()
    logging.getLogger().addHandler(records)
    try:
        extract(data)
    finally:
        logging.getLogger().removeHandler(records)
    return ExtractedCv(" ".join(records.levels), "text")


def scripted(data: bytes) -> ExtractedCv:
    """Hangs, exits, allocates 1 GiB, reports its limits or the records it logged when the
    file says so."""
    if data == b"hang":
        time.sleep(3600)
    if data == b"exit":
        os._exit(3)
    if data == b"hog":
        return ExtractedCv(str(len(bytearray(1024**3))), "text")
    if data == b"limits" and sys.platform != "win32":
        memory, _ = resource.getrlimit(resource.RLIMIT_AS)
        cpu, _ = resource.getrlimit(resource.RLIMIT_CPU)
        return ExtractedCv(f"{memory} {cpu}", "text")
    if data.startswith(LOGGED):
        return logged(data.removeprefix(LOGGED))
    return extract(data)
