import asyncio
import codecs
import contextlib
import contextvars
import functools
import io
import json
import math
import multiprocessing
import re
import sys
import threading
import time
import unicodedata
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import IO, Literal, Protocol

import pypdf
from defusedxml import DefusedXmlException
from defusedxml.ElementTree import DefusedXMLParser, ParseError
from pypdf.errors import LimitReachedError, PyPdfError
from pypdf.generic import PdfObject

from jobmatcher.errors import (
    CvTimedOut,
    CvUnreadable,
    JobMatcherError,
    ServerBusy,
    UnsupportedFileType,
)
from jobmatcher.logs import get_logger, quiet_pypdf

if sys.platform != "win32":
    import resource

log = get_logger(__name__)

FileKind = Literal["pdf", "docx", "text"]

MAX_CV_CHARS = 50_000
MIN_CV_CHARS = 50
MAX_PDF_PAGES = 30
# pypdf's own limits hold per stream and per page, and its defaults let one upload decode
# gigabytes or parse for minutes. The configuration is a context variable, so it is applied
# where the reader runs.
MAX_PDF_STREAM_BYTES = 4 * 1024 * 1024
PDF_CONFIGURATION = pypdf.Configuration(
    zlib_maximum_output_length=MAX_PDF_STREAM_BYTES,
    lzw_maximum_output_length=MAX_PDF_STREAM_BYTES,
    run_length_maximum_output_length=MAX_PDF_STREAM_BYTES,
    jbig2_maximum_output_length=MAX_PDF_STREAM_BYTES,
    brotli_maximum_output_length=MAX_PDF_STREAM_BYTES,
    array_based_stream_maximum_output_length=MAX_PDF_STREAM_BYTES,
    image_maximum_buffer_size=MAX_PDF_STREAM_BYTES,
    stream_decoding_work_maximum_length=4 * MAX_PDF_STREAM_BYTES,
    stream_parsing_work_maximum_count=200_000,
    xform_maximum_invocations_per_extraction=50,
)
# Pages are read until this many seconds have passed, well inside the extraction deadline.
PDF_READ_S = 5.0
# A DOCX is a zip: bound what it may expand to before reading any of it (zip bombs).
MAX_ZIP_ENTRIES = 1000
MAX_ZIP_UNCOMPRESSED = 50 * 1024 * 1024
# A Word CV's document.xml is well under 1 MiB. It is parsed in pieces until the text is full.
MAX_DOCUMENT_XML = 4 * 1024 * 1024
DOCUMENT_XML_CHUNK = 64 * 1024
# Files are read in child processes, one per slot; a child past the deadline is killed and
# replaced, so its slot is free again at the deadline.
# The reply is ASCII JSON, so an escaped character takes up to 12 bytes.
MAX_REPLY_BYTES = 12 * MAX_CV_CHARS + 1024
MAX_NAME_CHARS = 200

UNREADABLE = (
    "no text could be read from the file (a scanned PDF has none); paste the CV text instead"
)
TOO_SLOW = "the file took too long to read; paste the CV text instead"
CRASHED = "the file could not be read; paste the CV text instead"
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOCUMENT_XML = "word/document.xml"


@dataclass(frozen=True, slots=True)
class ExtractedCv:
    text: str
    kind: FileKind
    pages: int | None = None


# An OLE compound file: Word 97-2003 (.doc), and the container of an encrypted DOCX.
OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


def sniff(data: bytes) -> FileKind:
    """The type by content, never by the client's name or content type."""
    if b"%PDF-" in data[:1024]:
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        return "docx"
    if data.startswith(OLE_MAGIC):
        raise UnsupportedFileType(
            "the file is a password-protected DOCX or an old .doc file; save it as DOCX "
            "without a password, or paste the text"
        )
    if data.startswith(UTF16_BOMS):
        raise UnsupportedFileType("the text file is UTF-16; save it as UTF-8, or paste the text")
    if _looks_like_text(data):
        return "text"
    raise UnsupportedFileType("upload a PDF, DOCX, plain text or Markdown file")


def _looks_like_text(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    sample = decode_text(data[:8192])
    controls = sum(1 for c in sample if unicodedata.category(c) == "Cc" and c not in "\t\n\r\f")
    return controls <= len(sample) // 100


def decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Czech text from Windows tools; cp1250 leaves only five byte values undefined.
        return data.decode("cp1250", errors="replace")


# pypdf reports malformed files through its own errors and a range of builtin ones.
PDF_ERRORS = (
    PyPdfError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    # RecursionError, and NotImplementedError for an encryption it does not support.
    RuntimeError,
    ZeroDivisionError,
    OSError,
)


def pdf_text(data: bytes) -> tuple[str, int]:
    deadline = time.monotonic() + PDF_READ_S
    try:
        with pypdf.apply_configuration(PDF_CONFIGURATION):
            reader = pypdf.PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise CvUnreadable(
                    "the PDF is password-protected; remove the password or paste text"
                )
            return _pages_text(reader, deadline), len(reader.pages)
    except PDF_ERRORS as exc:
        log.info("unreadable pdf: %s", type(exc).__name__)
        raise CvUnreadable("the PDF file is damaged or not a PDF") from exc


def _pages_text(reader: pypdf.PdfReader, deadline: float) -> str:
    """Pages that draw the same content with the same resources give the same text, so each
    such pair is read once; a crafted file repeats one costly stream on every page."""
    parts: list[str] = []
    size = 0
    read: set[tuple[int, int]] = set()
    for page in reader.pages[:MAX_PDF_PAGES]:
        if size >= MAX_CV_CHARS:
            break
        if time.monotonic() > deadline:
            if size < MIN_CV_CHARS:
                raise CvTimedOut(TOO_SLOW)
            break
        key = (_identity(page.get("/Contents")), _identity(page.get("/Resources")))
        if key in read:
            continue
        read.add(key)
        parts.append(_page_text(page))
        size += len(parts[-1])
    return "\n".join(parts)


def _identity(value: object) -> int:
    """Indirect objects hash by reference, direct ones by value."""
    return value.hash_bin() if isinstance(value, PdfObject) else 0


def _page_text(page: pypdf.PageObject) -> str:
    try:
        return page.extract_text() or ""
    except LimitReachedError:
        # Over a per-stream limit: this page gives no text, the others still count.
        return ""


# zipfile raises zlib.error for a garbled stream, RuntimeError for an encrypted member and
# NotImplementedError (a RuntimeError) for a compression method it does not know.
ZIP_ERRORS = (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError, zlib.error, RuntimeError)


def docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive, _document_xml(archive) as document:
            return _document_text(document)
    except ZIP_ERRORS as exc:
        raise CvUnreadable("the DOCX file is damaged") from exc
    except (DefusedXmlException, ParseError) as exc:
        raise CvUnreadable("the DOCX file contains unsupported or malformed XML") from exc


def _document_xml(archive: zipfile.ZipFile) -> IO[bytes]:
    entries = archive.infolist()
    if len(entries) > MAX_ZIP_ENTRIES:
        raise CvUnreadable("the DOCX file has too many parts")
    if sum(e.file_size for e in entries) > MAX_ZIP_UNCOMPRESSED:
        raise CvUnreadable("the DOCX file expands to too much data")
    names = {e.filename for e in entries}
    if DOCUMENT_XML not in names:
        raise UnsupportedFileType("the zip file is not a Word document (DOCX)")
    # zipfile stops at the declared size, so a lying header cannot expand past it.
    if archive.getinfo(DOCUMENT_XML).file_size > MAX_DOCUMENT_XML:
        raise CvUnreadable("the DOCX file expands to too much data")
    return archive.open(DOCUMENT_XML)


_PARAGRAPH = f"{WORD_NS}p"
_TEXT = f"{WORD_NS}t"
_BREAKS = {f"{WORD_NS}tab": "\t", f"{WORD_NS}br": "\n", f"{WORD_NS}cr": "\n"}


def _document_text(document: IO[bytes]) -> str:
    """The XML goes to the parser in pieces, and parsing ends where the text reaches the CV
    limit. No tree is built, so markup without text costs time but no memory."""
    text = _DocumentText()
    parser = DefusedXMLParser(target=text, forbid_dtd=True)
    try:
        while chunk := document.read(DOCUMENT_XML_CHUNK):
            parser.feed(chunk)
        parser.close()
    except _TextFull:
        pass
    return text.joined()


class _TextFull(Exception):
    """Raised inside the parser's callbacks, which stops it in the middle of a piece."""


class _DocumentText:
    """Parser target that keeps the text of every paragraph, each once, also where paragraphs
    nest (text boxes): `w:t` text, tabs and breaks, and a newline where a paragraph starts."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._size = 0
        self._depth = 0
        self._in_text = False

    def start(self, tag: str, attrib: dict[str, str]) -> None:
        if tag == _PARAGRAPH:
            self._depth += 1
        self._in_text = tag == _TEXT
        if self._depth:
            self._add("\n" if tag == _PARAGRAPH else _BREAKS.get(tag, ""))

    def end(self, tag: str) -> None:
        if tag == _PARAGRAPH:
            self._depth -= 1
        self._in_text = False

    def data(self, data: str) -> None:
        if self._in_text and self._depth:
            self._add(data)

    def joined(self) -> str:
        return "".join(self._parts)

    def _add(self, piece: str) -> None:
        if not piece:
            return
        self._parts.append(piece)
        self._size += len(piece)
        if self._size >= MAX_CV_CHARS:
            raise _TextFull


def extract(data: bytes) -> ExtractedCv:
    kind = sniff(data)
    pages: int | None = None
    if kind == "pdf":
        text, pages = pdf_text(data)
    elif kind == "docx":
        text = docx_text(data)
    else:
        text = decode_text(data)
    text = _tidy(text)[:MAX_CV_CHARS]
    if len(text.strip()) < MIN_CV_CHARS:
        raise CvUnreadable(UNREADABLE)
    return ExtractedCv(text, kind, pages)


_BLANK_LINES = re.compile(r"\n{3,}")
# pypdf can return them from a PDF's ToUnicode map; UTF-8, and so the database, cannot hold one.
_SURROGATES = re.compile("[\ud800-\udfff]")


def _tidy(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _SURROGATES.sub("�", text)
    return _BLANK_LINES.sub("\n\n", text).strip()


class Pipe(Protocol):
    """One end of `multiprocessing.Pipe`, whose class differs between Windows and POSIX."""

    def send_bytes(self, buf: bytes) -> None: ...
    def recv_bytes(self, maxlength: int | None = None) -> bytes: ...
    def poll(self, timeout: float | None = 0.0) -> bool: ...
    def close(self) -> None: ...


READY = b"\x00"


class Extractor:
    """Reads CV files with `run` (`extract`) in `max_concurrent` child processes, one file per
    client at a time. A child past the deadline is killed and replaced, which frees its slot;
    where the OS has rlimits (Linux), each child is also capped in memory and CPU time."""

    def __init__(
        self,
        timeout_s: float,
        max_concurrent: int,
        run: Callable[[bytes], ExtractedCv] = extract,
        *,
        memory_bytes: int,
        start_timeout_s: float,
    ) -> None:
        self._workers = [
            _Worker(run, timeout_s, memory_bytes, start_timeout_s) for _ in range(max_concurrent)
        ]
        self._idle = list(self._workers)
        self._clients: set[str] = set()
        self._lock = threading.Lock()

    def busy(self) -> int:
        return len(self._workers) - len(self._idle)

    async def __call__(self, data: bytes, client_id: str) -> ExtractedCv:
        worker = self._take(client_id)
        run = functools.partial(self._run_and_release, worker, data, client_id)
        loop = asyncio.get_running_loop()
        # Shielded so that a cancelled request still lets the thread run and give the slot back.
        return await asyncio.shield(loop.run_in_executor(None, contextvars.copy_context().run, run))

    def close(self) -> None:
        for worker in self._workers:
            worker.close()

    def _take(self, client_id: str) -> "_Worker":
        with self._lock:
            if client_id in self._clients:
                raise ServerBusy("cv_extract_client", "your last CV file is still being read", 5)
            if not self._idle:
                raise ServerBusy("cv_extract", "too many CV files are being read", 5)
            self._clients.add(client_id)
            return self._idle.pop()

    def _run_and_release(self, worker: "_Worker", data: bytes, client_id: str) -> ExtractedCv:
        try:
            return worker.extract(data)
        finally:
            with self._lock:
                self._idle.append(worker)
                self._clients.discard(client_id)


class _Worker:
    """One child process reading one file at a time; used by one thread at a time."""

    def __init__(
        self,
        run: Callable[[bytes], ExtractedCv],
        timeout_s: float,
        memory_bytes: int,
        start_timeout_s: float,
    ) -> None:
        self._run = run
        self._timeout_s = timeout_s
        self._memory_bytes = memory_bytes
        self._start_timeout_s = start_timeout_s
        self._context = multiprocessing.get_context("spawn")
        self._process: BaseProcess | None = None
        self._conn: Pipe | None = None
        self._ready = False

    def extract(self, data: bytes) -> ExtractedCv:
        conn = self._started()
        try:
            conn.send_bytes(data)
            reply = conn.recv_bytes(MAX_REPLY_BYTES) if conn.poll(self._timeout_s) else None
        except (EOFError, OSError) as exc:
            log.warning("cv file reader exited: %s", self._exit_code())
            self._restart()
            raise CvUnreadable(CRASHED) from exc
        if reply is None:
            log.warning("cv file reading timed out after %.0fs", self._timeout_s)
            self._restart()
            raise CvTimedOut(TOO_SLOW)
        return _parse_reply(reply)

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.join(5)
        if self._conn is not None:
            self._conn.close()
        self._process = self._conn = None
        self._ready = False

    def _started(self) -> Pipe:
        """The pipe to a child that has finished starting; the deadline does not count that."""
        if self._process is None or not self._process.is_alive():
            self._restart()
        assert self._conn is not None
        self._ready = self._ready or _announced(self._conn, self._start_timeout_s)
        if not self._ready:
            self._restart()
            raise ServerBusy("cv_extract", "the CV file reader is not available", 5)
        return self._conn

    def _restart(self) -> None:
        self.close()
        ours, theirs = self._context.Pipe()
        cpu_s = math.ceil(self._timeout_s) + 1
        process = self._context.Process(
            target=_serve,
            args=(theirs, self._run, cpu_s, self._memory_bytes),
            name="cv-file-reader",
            daemon=True,
        )
        process.start()
        theirs.close()
        self._process, self._conn = process, ours

    def _exit_code(self) -> int | None:
        if self._process is None:
            return None
        self._process.join(1)
        return self._process.exitcode


def _announced(conn: Pipe, timeout_s: float) -> bool:
    try:
        return conn.poll(timeout_s) and conn.recv_bytes(len(READY)) == READY
    except (EOFError, OSError):
        return False


_ERRORS: dict[str, type[JobMatcherError]] = {
    error.__name__: error for error in (CvUnreadable, CvTimedOut, UnsupportedFileType)
}


def _parse_reply(reply: bytes) -> ExtractedCv:
    fields = json.loads(reply)
    if "error" in fields:
        if fields.get("cause"):
            log.info("unreadable cv file: %s", fields["cause"])
        raise _ERRORS.get(fields["error"], CvUnreadable)(fields["detail"])
    return ExtractedCv(fields["text"], fields["kind"], fields["pages"])


def _serve(conn: Pipe, run: Callable[[bytes], ExtractedCv], cpu_s: int, memory_bytes: int) -> None:
    """The child: one file in, one JSON reply out (no pickles from a process that parsed a
    hostile file), until the parent closes the pipe."""
    # The child does not run logs.configure_logging; the parent logs one line per failed file.
    quiet_pypdf()
    _limit_memory(memory_bytes)
    conn.send_bytes(READY)
    while True:
        try:
            data = conn.recv_bytes()
        except EOFError:
            return
        _limit_cpu(cpu_s)
        try:
            reply = _reply(run, data)
        except MemoryError:
            return  # the parent sees the pipe close and starts a fresh child
        conn.send_bytes(reply)


def _reply(run: Callable[[bytes], ExtractedCv], data: bytes) -> bytes:
    try:
        cv = run(data)
    except (CvUnreadable, UnsupportedFileType) as exc:
        cause = type(exc.__cause__).__name__ if exc.__cause__ else None
        error = {"error": type(exc).__name__, "detail": str(exc), "cause": cause}
        return json.dumps(error).encode()
    return json.dumps({"text": cv.text, "kind": cv.kind, "pages": cv.pages}).encode()


# setrlimit fails where a lower hard limit is already set or the OS has no such limit; Windows
# has no rlimits at all, and its children run unlimited.
def _limit_memory(memory_bytes: int) -> None:
    if sys.platform != "win32":
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))


def _limit_cpu(seconds: int) -> None:
    """The child serves many files, so its CPU limit moves with each one: SIGXCPU ends it
    should the parent fail to kill it at the deadline."""
    if sys.platform != "win32":
        used = resource.getrusage(resource.RUSAGE_SELF)
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        soft = math.ceil(used.ru_utime + used.ru_stime) + seconds
        if hard != resource.RLIM_INFINITY:
            soft = min(soft, hard)
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def safe_name(name: str | None) -> str:
    base = re.split(r"[\\/]", name or "")[-1]
    cleaned = "".join(c for c in base if unicodedata.category(c)[0] != "C").strip()
    return cleaned[:MAX_NAME_CHARS] or "cv"
