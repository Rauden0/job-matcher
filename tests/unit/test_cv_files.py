import asyncio
import io
import json
import logging
import math
import sys
import time
import tracemalloc
import uuid
import zipfile
import zlib
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import cv_file_readers
import httpx
import pypdf
import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY
from starlette.datastructures import FormData
from starlette.requests import Request

from jobmatcher.api import deps
from jobmatcher.api.captcha import Turnstile
from jobmatcher.api.main import create_app
from jobmatcher.api.routes import cv_files as cv_files_route
from jobmatcher.budget.limits import WINDOW, MemoryRateStore, Rate, RequestLimiter
from jobmatcher.cv import files
from jobmatcher.cv.files import ExtractedCv, Extractor, extract, safe_name, sniff
from jobmatcher.cv.profile import CvProfile
from jobmatcher.cv.service import StoredCv
from jobmatcher.errors import CvTimedOut, CvUnreadable, ServerBusy, UnsupportedFileType
from jobmatcher.logs import configure_logging, stop_logging

CV_LINE = "Python developer in Brno, 5 years with FastAPI and PostgreSQL."


def pdf(*pages: str, extra_stream: bytes | None = None) -> bytes:
    """A minimal valid PDF with one Helvetica text line per page, built with correct offsets."""
    objects: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font = 3 + 2 * n
    for i, text in enumerate(pages):
        content = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R"
            f" /Resources << /Font << /F1 {font} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 712 Td ({text}) Tj ET".encode()
        if extra_stream is not None and i == 0:
            stream = extra_stream
            objects.append(
                f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode()
                + stream
                + b"\nendstream"
            )
            continue
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    return raw_pdf(*objects)


def raw_pdf(*objects: bytes) -> bytes:
    """A PDF of numbered objects, the first being the catalog, with correct xref offsets."""
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    out += trailer.encode()
    return bytes(out)


def stream(data: bytes, entries: str = "", *, flate: bool = False) -> bytes:
    if flate:
        data = zlib.compress(data, 9)
        entries += " /Filter /FlateDecode"
    return f"<< /Length {len(data)}{entries} >>\nstream\n".encode() + data + b"\nendstream"


def text_ops(text: str) -> bytes:
    return f"BT /F1 12 Tf 72 712 Td ({text}) Tj ET".encode()


FONT_RESOURCES = "/Font << /F1 3 0 R >>"


def pages_pdf(contents: list[int], *shared: bytes, resources: str = FONT_RESOURCES) -> bytes:
    """Objects 1-3 are the catalog, the page tree and a font, `shared` starts at 4 and the
    pages follow, each drawing the object numbered in `contents`."""
    first_page = 4 + len(shared)
    kids = " ".join(f"{first_page + i} 0 R" for i in range(len(contents)))
    pages = [
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {c} 0 R"
        f" /Resources << {resources} >> >>".encode()
        for c in contents
    ]
    return raw_pdf(
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(contents)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        *shared,
        *pages,
    )


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx(*paragraphs: str, document: str | None = None, extra: int = 0) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = document or f'<?xml version="1.0"?><w:document {W}><w:body>{body}</w:body></w:document>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", xml)
        for i in range(extra):
            archive.writestr(f"word/media/{i}.txt", "")
    return buffer.getvalue()


def test_pdf_text_is_extracted_with_its_page_count() -> None:
    result = extract(pdf(CV_LINE, "Skills: Docker, Kubernetes, Terraform and AWS."))
    assert result.kind == "pdf" and result.pages == 2
    assert "FastAPI" in result.text and "Terraform" in result.text


def test_pdf_reads_at_most_the_page_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files, "MAX_PDF_PAGES", 2)
    result = extract(pdf(CV_LINE, CV_LINE, "page three is never read at all, really"))
    assert result.pages == 3 and "three" not in result.text


def test_pdf_without_a_text_layer_is_unreadable() -> None:
    with pytest.raises(CvUnreadable, match="paste"):
        extract(pdf(""))


def test_corrupt_pdf_is_unreadable() -> None:
    with pytest.raises(CvUnreadable):
        extract(b"%PDF-1.7\n" + b"\x8f garbage " * 200)


def test_password_protected_pdf_is_unreadable() -> None:
    writer = pypdf.PdfWriter(clone_from=io.BytesIO(pdf(CV_LINE)))
    writer.encrypt(user_password="secret", owner_password="owner", algorithm="AES-128")
    out = io.BytesIO()
    writer.write(out)
    with pytest.raises(CvUnreadable, match="password"):
        extract(out.getvalue())


def test_pdf_with_only_an_owner_password_is_read() -> None:
    writer = pypdf.PdfWriter(clone_from=io.BytesIO(pdf(CV_LINE)))
    writer.encrypt(user_password="", owner_password="owner", algorithm="AES-128")
    out = io.BytesIO()
    writer.write(out)
    assert "FastAPI" in extract(out.getvalue()).text


def test_pdf_stream_bomb_does_not_expand_without_bound() -> None:
    # 200 MB of zeros compress to ~200 kB; pypdf stops inflating at its output limit.
    bomb = zlib.compress(b"\x00" * (200 * 1024 * 1024), 9)
    with pytest.raises(CvUnreadable):
        extract(pdf(CV_LINE, extra_stream=bomb))


def test_pdf_streams_decode_to_a_few_megabytes_each() -> None:
    # Pages of 16 MiB Flate streams (16 kB each in the file) held ~16 MiB apiece in memory.
    blank = [stream(b" " * (16 * 1024 * 1024), flate=True) for _ in range(5)]
    data = pages_pdf([4, 5, 6, 7, 8, 9], *blank, stream(text_ops(CV_LINE)))
    tracemalloc.start()
    try:
        result = extract(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "FastAPI" in result.text
    assert peak < 32 * 1024 * 1024


def test_pdf_pages_repeating_one_content_stream_are_read_once() -> None:
    # The review's CPU case: 30 pages drawing one costly stream were each parsed again.
    result = extract(pages_pdf([4] * 10, stream(text_ops(CV_LINE), flate=True)))
    assert result.pages == 10
    assert result.text.count("FastAPI") == 1


def test_pdf_pages_sharing_content_but_not_resources_are_each_read() -> None:
    form = " /Type /XObject /Subtype /Form /BBox [0 0 600 100] /Resources << {} >>"
    first = stream(text_ops(CV_LINE), form.format(FONT_RESOURCES))
    second = stream(text_ops("Skills: Docker and Kubernetes."), form.format(FONT_RESOURCES))
    data = raw_pdf(
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [7 0 R 8 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        stream(b"/Fm0 Do"),
        first,
        second,
        *(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
            f" /Resources << /XObject << /Fm0 {n} 0 R >> >> >>".encode()
            for n in (5, 6)
        ),
    )
    text = extract(data).text
    assert "FastAPI" in text and "Kubernetes" in text


def test_pdf_page_over_the_parsing_budget_gives_no_text() -> None:
    # 280,000 tokens: pypdf's default budget of 2,000,000 parses this in about a second.
    costly = b"1 0 0 1 0 0 cm\n" * 40_000 + text_ops("Hidden")
    result = extract(pages_pdf([4, 5], stream(costly, flate=True), stream(text_ops(CV_LINE))))
    assert "FastAPI" in result.text
    assert "Hidden" not in result.text


def test_pdf_form_xobject_invocations_are_capped() -> None:
    form = stream(
        text_ops("Form"),
        f" /Type /XObject /Subtype /Form /BBox [0 0 600 100] /Resources << {FONT_RESOURCES} >>",
    )
    page = stream(text_ops(CV_LINE) + b"\n" + b"/Fm0 Do\n" * 200)
    data = pages_pdf([5], form, page, resources=f"{FONT_RESOURCES} /XObject << /Fm0 4 0 R >>")
    text = extract(data).text
    assert "FastAPI" in text
    assert 1 <= text.count("Form") <= 50


def test_pdf_reading_stops_between_pages_at_its_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    read_page = files._page_text

    def slow_page(page: pypdf.PageObject) -> str:
        text = read_page(page)
        time.sleep(0.3)
        return text

    monkeypatch.setattr(files, "PDF_READ_S", 0.2)
    monkeypatch.setattr(files, "_page_text", slow_page)
    result = extract(pdf(CV_LINE, "Skills: Docker, Kubernetes, Terraform and AWS."))
    assert "FastAPI" in result.text and "Terraform" not in result.text


def test_pdf_past_its_deadline_without_text_is_too_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files, "PDF_READ_S", -1.0)
    with pytest.raises(CvUnreadable, match="too long"):
        extract(pdf(CV_LINE))


def noisy_pdf() -> bytes:
    """A readable PDF whose resources have 50 keys that are not names: pypdf works around each
    and logs two warnings, as for the review's 20,000 keys that logged 40,000 lines."""
    bogus = " (Jana Novakova) 1" * 50
    return pages_pdf([4], stream(text_ops(CV_LINE)), resources=FONT_RESOURCES + bogus)


def test_pypdf_warnings_stay_out_of_the_app_log() -> None:
    root, pypdf_logger = logging.getLogger(), logging.getLogger("pypdf")
    saved = root.handlers[:], root.level, pypdf_logger.level
    log_file = io.StringIO()
    try:
        configure_logging("INFO", "json", log_file)
        assert "FastAPI" in extract(noisy_pdf()).text
        logging.getLogger("pypdf._cmap").error("kept")
        stop_logging()
    finally:
        stop_logging()
        root.handlers[:], level, pypdf_level = saved
        root.setLevel(level)
        pypdf_logger.setLevel(pypdf_level)
    lines = [json.loads(line) for line in log_file.getvalue().splitlines()]
    assert [line["msg"] for line in lines if line["logger"].startswith("pypdf")] == ["kept"]


def test_docx_paragraphs_are_extracted() -> None:
    result = extract(docx(CV_LINE, "Zkušenosti: Python, Django, PostgreSQL, Docker, Linux."))
    assert result.kind == "docx" and result.pages is None
    assert result.text.splitlines()[1].startswith("Zkušenosti")


def document(body: str) -> str:
    return f'<?xml version="1.0"?><w:document {W}><w:body>{body}</w:body></w:document>'


def in_text_box(*runs: str) -> str:
    """A paragraph of `runs`, as Word nests a text box's paragraphs inside a run."""
    return "<w:p>" + "".join(runs) + "</w:p>"


def text_run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


def box_run(paragraph: str) -> str:
    return f"<w:r><w:pict><w:txbxContent>{paragraph}</w:txbxContent></w:pict></w:r>"


def test_nested_docx_paragraphs_are_read_once() -> None:
    deepest = in_text_box(text_run("Deepest: Kubernetes, Terraform and AWS."))
    inner = in_text_box(text_run("Inner: Docker and Linux."), box_run(deepest))
    body = in_text_box(text_run(CV_LINE), box_run(inner), text_run("Outer tail"))
    text = extract(docx(document=document(body))).text
    for part in (CV_LINE, "Inner:", "Deepest:", "Outer tail"):
        assert text.count(part) == 1, part


def test_deeply_nested_docx_is_read_in_linear_time() -> None:
    # The review's 685-byte file: 10,000 nested empty paragraphs took 31 s.
    depth = 10_000
    body = "<w:p><w:r>" * depth + "</w:r></w:p>" * depth
    data = docx(document=document(text_run(CV_LINE).join(["<w:p>", "</w:p>"]) + body))
    started = time.perf_counter()
    assert "FastAPI" in extract(data).text
    assert time.perf_counter() - started < 3


def test_docx_text_nested_around_a_long_run_is_not_repeated() -> None:
    # Depth 100 around 5 MB of text held ~1 GB; each level repeated the whole run.
    run = text_run(f"{CV_LINE} " + "x" * 20_000)
    body = box_run(in_text_box(run))
    for _ in range(50):
        body = box_run(in_text_box(body))
    text = extract(docx(document=document(in_text_box(body)))).text
    assert text.count("FastAPI") == 1


def test_docx_reading_stops_at_the_cv_limit() -> None:
    long = in_text_box(text_run("x" * files.MAX_CV_CHARS))
    xml = document(in_text_box(text_run(CV_LINE)) + long)
    # Anything after the limit is never parsed, so it cannot cost anything either.
    text = extract(docx(document=xml.replace("</w:body>", "<broken></w:body>"))).text
    assert text.startswith(CV_LINE) and len(text) == files.MAX_CV_CHARS


def traced_extract(data: bytes) -> tuple[ExtractedCv, int]:
    """The result and the peak of memory allocated while reading."""
    tracemalloc.start()
    try:
        result = extract(data)
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


MIB = 1024 * 1024


def test_docx_is_read_only_up_to_the_cv_limit() -> None:
    # Nearly 4 MiB of text paragraphs: the whole document.xml was decompressed into memory.
    body = in_text_box(text_run(CV_LINE)) * (4 * MIB // 100)
    result, peak = traced_extract(docx(document=document(body)))
    assert len(result.text) == files.MAX_CV_CHARS
    assert peak < 2 * MIB


def test_docx_markup_without_text_is_read_in_little_memory() -> None:
    # The review's 30 KB DOCX of 20 MiB of markup held ~320 MB; every element stayed in a tree.
    body = "<w:bookmarkEnd/>" * (MIB // 16) + in_text_box(text_run(CV_LINE))
    result, peak = traced_extract(docx(document=document(body)))
    assert result.text == CV_LINE
    assert peak < 2 * MIB


def test_docx_document_over_4_mib_is_refused_before_it_is_read() -> None:
    padding = " " * (4 * MIB)
    with pytest.raises(CvUnreadable, match="expands"):
        extract(docx(document=document(in_text_box(text_run(CV_LINE)) + padding)))


def test_docx_with_entity_expansion_is_refused() -> None:
    laughs = (
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        f"<w:document {W}><w:body><w:p><w:r><w:t>&b;</w:t></w:r></w:p></w:body></w:document>"
    )
    with pytest.raises(CvUnreadable, match="XML"):
        extract(docx(document=laughs))


def test_docx_with_a_dtd_is_refused() -> None:
    declared = (
        '<?xml version="1.0"?><!DOCTYPE d>'
        f"<w:document {W}><w:body><w:p><w:r><w:t>{CV_LINE}</w:t></w:r></w:p></w:body></w:document>"
    )
    with pytest.raises(CvUnreadable, match="XML"):
        extract(docx(document=declared))


def test_lone_surrogates_are_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files, "pdf_text", lambda data: (f"{CV_LINE} \ud800 end", 1))
    result = extract(b"%PDF-1.7")
    assert result.text.endswith("� end")
    assert result.text.encode()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (bytes.fromhex("d0cf11e0a1b11ae1") + bytes(64), "password-protected DOCX"),
        (CV_LINE.encode("utf-16"), "UTF-16"),
        (b"\xfe\xff" + CV_LINE.encode("utf-16-be"), "UTF-16"),
    ],
)
def test_unsupported_encodings_and_containers_say_what_to_do(data: bytes, message: str) -> None:
    with pytest.raises(UnsupportedFileType, match=message):
        extract(data)


def test_docx_with_too_many_entries_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files, "MAX_ZIP_ENTRIES", 10)
    with pytest.raises(CvUnreadable, match="too many"):
        extract(docx(CV_LINE, extra=20))


def test_docx_that_expands_too_far_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files, "MAX_ZIP_UNCOMPRESSED", 64 * 1024)
    padding = "x" * (128 * 1024)
    with pytest.raises(CvUnreadable, match="expands"):
        extract(docx(CV_LINE, padding))


def test_zip_without_a_word_document_is_unsupported() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", CV_LINE)
    with pytest.raises(UnsupportedFileType):
        extract(buffer.getvalue())


def test_truncated_docx_is_unreadable() -> None:
    with pytest.raises(CvUnreadable):
        extract(docx(CV_LINE)[:60])


def _corrupted(data: bytes, *, flags: int = 0, method: int | None = None) -> bytes:
    """`data` with the document's local and central headers patched, or its stream garbled."""
    out = bytearray(data)
    name = b"word/document.xml"
    local = out.rfind(b"PK\x03\x04", 0, out.find(name))
    central = out.rfind(b"PK\x01\x02", 0, out.rfind(name))
    if flags:
        out[local + 6] |= flags
        out[central + 8] |= flags
    if method is not None:
        out[local + 8] = method
        out[central + 10] = method
    if not flags and method is None:
        start = out.find(name) + len(name)
        out[start : start + 2] = b"\xff\xff"
    return bytes(out)


@pytest.mark.parametrize(
    "variant",
    [{}, {"flags": 1}, {"method": 99}],
    ids=["garbled-deflate-stream", "encrypted-member", "unknown-compression"],
)
def test_docx_the_zip_module_cannot_read_is_unreadable(variant: dict[str, int]) -> None:
    with pytest.raises(CvUnreadable):
        extract(_corrupted(docx(CV_LINE * 2), **variant))


def test_pdf_with_an_unsupported_encryption_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(*_: object, **__: object) -> None:
        raise NotImplementedError("Encryption V=9 NOT supported")

    monkeypatch.setattr(pypdf, "PdfReader", unsupported)
    with pytest.raises(CvUnreadable):
        extract(pdf(CV_LINE))


def test_utf8_text_and_markdown_are_read() -> None:
    result = extract(f"# Jan Novák\n\n{CV_LINE} Čeština, Žluťoučký kůň.".encode())
    assert result.kind == "text" and "Žluťoučký" in result.text


def test_cp1250_text_falls_back_from_utf8() -> None:
    text = f"Jan Novák, Brno. Zkušenosti s vývojem v Pythonu. {CV_LINE}"
    assert "Zkušenosti" in extract(text.encode("cp1250")).text


def test_text_is_capped_at_the_cv_limit() -> None:
    assert len(extract(("x" * 99 + "\n").encode() * 1000).text) == files.MAX_CV_CHARS


def test_binary_and_legacy_doc_files_are_unsupported() -> None:
    with pytest.raises(UnsupportedFileType):
        sniff(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100)
    with pytest.raises(UnsupportedFileType):
        sniff(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4)


def test_short_text_is_unreadable() -> None:
    with pytest.raises(CvUnreadable):
        extract(b"too short")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("C:\\Users\\jan\\cv.pdf", "cv.pdf"),
        ("../../etc/passwd", "passwd"),
        ("a\x00\nb", "ab"),
        (None, "cv"),
        ("", "cv"),
    ],
)
def test_file_names_are_reduced_to_a_safe_base_name(name: str | None, expected: str) -> None:
    assert safe_name(name) == expected


# The reader child processes. Each test's children start once (about a second on Windows);
# the deadline counts only from when a child is ready.

READER_TIMEOUT_S = 1.5
READER_MEMORY_BYTES = 512 * 1024 * 1024
CV_FILE = (CV_LINE + "\n").encode() * 2


def readers(max_concurrent: int) -> Extractor:
    return Extractor(
        READER_TIMEOUT_S,
        max_concurrent,
        run=cv_file_readers.scripted,
        memory_bytes=READER_MEMORY_BYTES,
        start_timeout_s=30.0,
    )


@pytest.fixture
def reader() -> Iterator[Extractor]:
    extractor = readers(1)
    yield extractor
    extractor.close()


async def until_busy(extractor: Extractor, busy: int) -> None:
    for _ in range(3000):
        if extractor.busy() == busy:
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"never {busy} busy")


async def test_extractor_reads_files_in_a_child_process(reader: Extractor) -> None:
    result = await reader(CV_FILE, "a")
    assert result.kind == "text" and "FastAPI" in result.text
    with pytest.raises(CvUnreadable, match="damaged"):
        await reader(b"%PDF-1.7\n" + b"\x8f garbage " * 200, "a")
    with pytest.raises(UnsupportedFileType):
        await reader(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4, "a")
    assert reader.busy() == 0


async def test_extractor_kills_a_reader_at_the_deadline_and_frees_its_slot(
    reader: Extractor,
) -> None:
    await reader(CV_FILE, "a")
    started = time.perf_counter()
    with pytest.raises(CvTimedOut, match="too long"):
        await reader(b"hang", "a")
    assert time.perf_counter() - started < READER_TIMEOUT_S + 2
    assert reader.busy() == 0
    assert "FastAPI" in (await reader(CV_FILE, "b")).text


async def test_extractor_refuses_while_every_reader_is_busy(reader: Extractor) -> None:
    hung = asyncio.create_task(reader(b"hang", "a"))
    await until_busy(reader, 1)
    with pytest.raises(ServerBusy, match="too many"):
        await reader(CV_FILE, "b")
    with pytest.raises(CvTimedOut):
        await hung


async def test_extractor_reads_one_file_per_client_at_a_time() -> None:
    extractor = readers(2)
    try:
        hung = asyncio.create_task(extractor(b"hang", "a"))
        await until_busy(extractor, 1)
        with pytest.raises(ServerBusy, match="still being read"):
            await extractor(CV_FILE, "a")
        assert "FastAPI" in (await extractor(CV_FILE, "b")).text
        with pytest.raises(CvTimedOut):
            await hung
    finally:
        extractor.close()


async def test_a_cancelled_upload_gives_its_slot_back_at_the_deadline(reader: Extractor) -> None:
    upload = asyncio.create_task(reader(b"hang", "a"))
    await until_busy(reader, 1)
    upload.cancel()
    with pytest.raises(asyncio.CancelledError):
        await upload
    await until_busy(reader, 0)
    assert "FastAPI" in (await reader(CV_FILE, "a")).text


async def test_a_reader_that_dies_is_replaced(reader: Extractor) -> None:
    with pytest.raises(CvUnreadable, match="could not be read"):
        await reader(b"exit", "a")
    assert "FastAPI" in (await reader(CV_FILE, "a")).text


async def test_readers_log_no_pypdf_warnings(reader: Extractor) -> None:
    # The child's root logger keeps Python's defaults, so a warning would reach stderr.
    logged = await reader(cv_file_readers.LOGGED + noisy_pdf(), "a")
    assert logged.text == ""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no rlimits")
async def test_readers_are_capped_in_memory_and_cpu_time(reader: Extractor) -> None:
    with pytest.raises(CvUnreadable, match="could not be read"):
        await reader(b"hog", "a")
    memory, cpu = (await reader(b"limits", "a")).text.split()
    assert int(memory) == READER_MEMORY_BYTES
    assert 0 < int(cpu) <= math.ceil(READER_TIMEOUT_S) + 1 + 60


def test_busy_readers_are_exported_as_a_gauge() -> None:
    deps.get_cv_file_extractor.cache_clear()
    extractor = deps.get_cv_file_extractor()
    try:
        assert REGISTRY.get_sample_value("jobmatcher_cv_extract_slots_busy") == 0
        extractor._idle.pop()
        assert REGISTRY.get_sample_value("jobmatcher_cv_extract_slots_busy") == 1
    finally:
        extractor.close()
        deps.get_cv_file_extractor.cache_clear()


# The route


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    created: list[str] = []

    async def create_cv(_s: Any, text: str, owner: str, _x: Any) -> Any:
        created.append(text)
        cv_id = uuid.UUID("00000000-0000-0000-0000-000000000001")
        return StoredCv(cv_id, CvProfile(skills=["python"]), datetime(2026, 12, 31, 8, tzinfo=UTC))

    async def no_session() -> Any:
        yield SimpleNamespace()

    monkeypatch.setattr(cv_files_route, "create_cv", create_cv)
    application = create_app()
    application.dependency_overrides[deps.get_cv_extractor] = lambda: None
    application.dependency_overrides[deps.get_session] = no_session
    application.state.created = created
    yield application


def client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


async def test_upload_returns_the_profile_and_the_source_file(app: FastAPI) -> None:
    async with client(app) as http:
        response = await http.post(
            "/cv/file", files={"file": ("Můj životopis.pdf", pdf(CV_LINE), "text/plain")}
        )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["source_file"] == {"name": "Můj životopis.pdf", "type": "pdf", "pages": 1}
    assert body["profile"]["skills"] == ["python"]
    assert body["expires_at"] == "2026-12-31T08:00:00Z"
    assert "FastAPI" in app.state.created[0]
    assert "set-cookie" in response.headers


async def test_text_upload_has_no_page_count(app: FastAPI) -> None:
    async with client(app) as http:
        response = await http.post("/cv/file", files={"file": ("cv.md", CV_LINE.encode() * 2)})
    assert response.json()["source_file"] == {"name": "cv.md", "type": "text"}


async def test_upload_over_the_route_limit_is_413(app: FastAPI) -> None:
    big = b"a" * (5 * 1024 * 1024 + 1)
    async with client(app) as http:
        response = await http.post("/cv/file", files={"file": ("cv.txt", big)})
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


async def test_upload_larger_than_the_global_limit_is_accepted(app: FastAPI) -> None:
    text = (CV_LINE + "\n").encode() * 6000  # ~380 kB, over MAX_REQUEST_BODY_BYTES
    async with client(app) as http:
        response = await http.post("/cv/file", files={"file": ("cv.txt", text)})
    assert response.status_code == 201
    assert len(app.state.created[0]) == files.MAX_CV_CHARS


@pytest.mark.parametrize(
    ("content", "status", "code"),
    [
        (b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4, 415, "unsupported_file_type"),
        (pdf(""), 422, "cv_unreadable"),
    ],
)
async def test_unusable_files_get_their_error(
    app: FastAPI, content: bytes, status: int, code: str
) -> None:
    async with client(app) as http:
        response = await http.post("/cv/file", files={"file": ("cv.pdf", content)})
    assert (response.status_code, response.json()["code"]) == (status, code)
    assert app.state.created == []


def failing_reader(app: FastAPI, error: Exception) -> None:
    """One upload a minute, and a reader that always fails with `error`."""

    async def read(_data: bytes, _client_id: str) -> ExtractedCv:
        raise error

    limiter = RequestLimiter(MemoryRateStore(), {"cv_upload": [Rate(1, WINDOW)]})
    app.dependency_overrides[deps.get_request_limiter] = lambda: limiter
    app.dependency_overrides[deps.get_cv_file_extractor] = lambda: read


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ServerBusy("cv_extract", "too many CV files are being read", 5), 503),
        (CvTimedOut(files.TOO_SLOW), 422),
    ],
    ids=["busy", "timed-out"],
)
async def test_uploads_the_server_did_not_read_are_not_counted(
    app: FastAPI, error: Exception, status: int
) -> None:
    failing_reader(app, error)
    async with client(app) as http:
        for _ in range(3):
            response = await http.post("/cv/file", files={"file": ("cv.txt", CV_FILE)})
            assert response.status_code == status, response.text


async def test_unreadable_uploads_are_counted(app: FastAPI) -> None:
    failing_reader(app, CvUnreadable(files.UNREADABLE))
    async with client(app) as http:
        first = await http.post("/cv/file", files={"file": ("cv.txt", CV_FILE)})
        second = await http.post("/cv/file", files={"file": ("cv.txt", CV_FILE)})
    assert (first.status_code, second.status_code) == (422, 429)


async def test_cross_site_upload_is_rejected(app: FastAPI) -> None:
    async with client(app) as http:
        for site in ("cross-site", "same-site"):
            response = await http.post(
                "/cv/file",
                files={"file": ("cv.txt", CV_LINE.encode() * 2)},
                headers={"Sec-Fetch-Site": site},
            )
            assert response.status_code == 403, site
            assert response.json()["code"] == "csrf_rejected"


def parsed_bodies(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    parsed: list[int] = []
    parse = Request._get_form

    async def spy(self: Request, **limits: Any) -> FormData:
        parsed.append(1)
        return await parse(self, **limits)

    monkeypatch.setattr(Request, "_get_form", spy)
    return parsed


async def test_refused_uploads_are_not_parsed(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed = parsed_bodies(monkeypatch)
    failing_reader(app, CvUnreadable(files.UNREADABLE))
    upload = {"file": ("cv.txt", CV_FILE)}
    async with client(app) as http:
        cross = await http.post("/cv/file", files=upload, headers={"Sec-Fetch-Site": "cross-site"})
        app.dependency_overrides[deps.get_captcha] = lambda: Turnstile("secret")
        no_token = await http.post("/cv/file", files=upload)
        over_quota = await http.post("/cv/file", files=upload)
    assert [r.status_code for r in (cross, no_token, over_quota)] == [403, 403, 429]
    assert parsed == []


def multipart(disposition: str) -> bytes:
    lines = ["--x", f"Content-Disposition: form-data; {disposition}", "", "a", "--x--"]
    return "\r\n".join(lines).encode()


@pytest.mark.parametrize(
    ("content", "status"),
    [
        (multipart('name="other"; filename="a"'), 422),
        (multipart('name="file"'), 400),
        (b"not a multipart body", 400),
    ],
    ids=["other-name", "plain-field", "malformed"],
)
async def test_upload_without_a_file_part_is_refused(
    app: FastAPI, content: bytes, status: int
) -> None:
    headers = {"Content-Type": "multipart/form-data; boundary=x"}
    async with client(app) as http:
        response = await http.post("/cv/file", content=content, headers=headers)
    assert response.status_code == status, response.text
    assert app.state.created == []


async def test_json_upload_to_the_file_route_is_rejected(app: FastAPI) -> None:
    async with client(app) as http:
        response = await http.post("/cv/file", json={"text": CV_LINE})
    assert response.status_code == 403


async def test_multipart_is_still_rejected_on_the_json_route(app: FastAPI) -> None:
    async with client(app) as http:
        response = await http.post("/cv", files={"file": ("cv.txt", CV_LINE.encode() * 2)})
    assert response.status_code == 403
