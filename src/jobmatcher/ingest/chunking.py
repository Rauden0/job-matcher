import math
import re
from collections.abc import Callable, Iterator
from functools import lru_cache
from itertools import groupby, islice
from pathlib import Path

from jobmatcher.domain import Chunk, JobFacts
from jobmatcher.ingest.normalize import (
    boilerplate_facts,
    is_boilerplate_heading,
    is_boilerplate_line,
)
from jobmatcher.logs import get_logger

log = get_logger(__name__)

# Chunks of one posting, the profile chunk included: every one is embedded and indexed.
MAX_CHUNKS = 40
# multilingual-e5-small reads 512 tokens and cuts the rest. Of those, the embedder's
# "passage: " prefix and the two special tokens take five; the rest is headroom for the
# newline after the header.
EMBEDDING_WINDOW_TOKENS = 512
_RESERVED_TOKENS = 8
# Without the model's tokenizer, a word counts one token per two characters. On Czech and
# English postings e5 averages 3.6 characters per token (2.8 in the densest posting), so the
# estimate overshoots every 250-word stretch by half or more: chunks come out smaller than
# they could be, but the model never cuts them.
_CHARS_PER_TOKEN_ESTIMATE = 2
# A longer "word" is a URL with tracking, an inline blob or a run of symbols: its tail says
# nothing, and whole it could fill a chunk on its own.
_MAX_WORD_CHARS = 100
# Room for text in every chunk, however long the title and company.
_MIN_PIECE_TOKENS = 128

TokenCounter = Callable[[list[str]], list[int]]
"""Tokens of each text without special tokens, as the embedding model counts them."""


def estimate_tokens(texts: list[str]) -> list[int]:
    return [
        sum(math.ceil(len(word) / _CHARS_PER_TOKEN_ESTIMATE) for word in text.split())
        for text in texts
    ]


def model_token_counter(model_name: str) -> TokenCounter | None:
    """The embedding model's own tokenizer, when it is installed and the model was downloaded
    (loading the embedder does that); this never fetches anything."""
    try:
        from huggingface_hub import hf_hub_download  # optional dependency
        from tokenizers import Tokenizer  # optional dependency
    except ImportError:
        return None
    local = Path(model_name, "tokenizer.json")
    try:
        path = (
            local
            if local.is_file()
            else hf_hub_download(model_name, "tokenizer.json", local_files_only=True)
        )
        tokenizer = Tokenizer.from_file(str(path))
    except (OSError, ValueError):
        return None

    def count(texts: list[str]) -> list[int]:
        return [len(e.ids) for e in tokenizer.encode_batch(texts, add_special_tokens=False)]

    return count


@lru_cache
def token_counter(model_name: str) -> TokenCounter:
    counter = model_token_counter(model_name)
    if counter is None:
        log.info("chunks are sized by a character estimate: no tokenizer of %s", model_name)
        return estimate_tokens
    log.info("chunks are sized by the tokenizer of %s", model_name)
    return counter


_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "requirements",
        re.compile(
            r"require|qualif|you have|you bring|must have|what we expect|"
            r"požad|co bys měl|očekáv|potřebovat|co potřebuj",
            re.I,
        ),
    ),
    ("nice_to_have", re.compile(r"nice to have|bonus|plus|preferred|výhod", re.I)),
    (
        "responsibilities",
        re.compile(
            r"responsib|what you.ll do|your role|day to day|tasks|"
            r"duties|náplň|budeš|budete|co vás čeká|úkol",
            re.I,
        ),
    ),
    ("benefits", re.compile(r"benefit|we offer|what we offer|perks|nabízíme", re.I)),
]


# Benefits, company blurbs and GDPR text match almost any query and say nothing about the
# job, so they are not embedded; only their pay and work-mode lines are kept.
_BOILERPLATE_SECTIONS = {"benefits", "boilerplate"}


def _classify(heading: str) -> str | None:
    for name, pattern in _SECTION_PATTERNS:
        if pattern.search(heading):
            return name
    return "boilerplate" if is_boilerplate_heading(heading) else None


def _carried(section: str | None) -> str | None:
    """An unrecognised heading continues the section, unless that would drop it as
    boilerplate: better to embed some benefits than lose a requirements list."""
    return None if section in _BOILERPLATE_SECTIONS else section


def _searchable(section: str | None, body: str) -> str:
    lines = [line for line in body.splitlines() if not is_boilerplate_line(line)]
    if section in _BOILERPLATE_SECTIONS:
        lines = boilerplate_facts(lines)
    return "\n".join(lines).strip()


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, str]] = []
    current_name: str | None = "about"
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        is_heading = stripped.startswith("## ") or (
            0 < len(stripped) <= 60 and stripped.endswith(":")
        )
        if is_heading:
            if current:
                sections.append((current_name, "\n".join(current).strip()))
            current_name = _classify(stripped) or _carried(current_name)
            current = [stripped.removeprefix("## ")]
        else:
            current.append(line)
    if current:
        sections.append((current_name, "\n".join(current).strip()))
    return [(name, body) for name, body in sections if body]


def _merged_sections(text: str) -> Iterator[tuple[str | None, str]]:
    """Neighbouring sections of one kind share chunks, so that many short headings (a list of
    "Label:" lines) do not each become a chunk."""
    for name, group in groupby(_split_sections(text), key=lambda section: section[0]):
        yield name, "\n".join(_searchable(name, body) for _, body in group)


def _packed(words: list[str], counts: list[int], budget: int) -> Iterator[str]:
    piece: list[str] = []
    used = 0
    for word, tokens in zip(words, counts, strict=True):
        if piece and used + tokens > budget:
            yield " ".join(piece)
            piece, used = [], 0
        piece.append(word)
        used += tokens
    if piece:
        yield " ".join(piece)


def _pieces(text: str, budget: int, count: TokenCounter) -> Iterator[tuple[str | None, str]]:
    for section, body in _merged_sections(text):
        words = [word[:_MAX_WORD_CHARS] for word in body.split()]
        for piece in _packed(words, count(words), budget):
            yield section, piece


def chunk_posting(
    title: str, company: str, text: str, count_tokens: TokenCounter = estimate_tokens
) -> list[Chunk]:
    """Split a posting by section, then by size, leaving out boilerplate; every chunk carries
    the title and company so it is self-explanatory when retrieved on its own, and fits the
    embedding model's window as ``count_tokens`` counts it. At most MAX_CHUNKS - 1 chunks,
    leaving room for the profile chunk; the rest of a longer text is not embedded."""
    header = f"{title} — {company}"
    [header_tokens] = count_tokens([header])
    budget = max(EMBEDDING_WINDOW_TOKENS - _RESERVED_TOKENS - header_tokens, _MIN_PIECE_TOKENS)
    pieces = islice(_pieces(text, budget, count_tokens), MAX_CHUNKS - 1)
    chunks = [
        Chunk(ord=n, section=section, content=f"{header}\n{piece}")
        for n, (section, piece) in enumerate(pieces)
    ]
    return chunks or [Chunk(ord=0, section=None, content=header)]


PROFILE_SECTION = "profile"


def profile_chunk(title: str, company: str, facts: JobFacts, ord: int) -> Chunk | None:
    """A short synthetic chunk of what the job is (title, seniority, skills): it matches
    "senior python backend" queries that long prose chunks dilute."""
    skills = list(dict.fromkeys([*facts.required_skills, *facts.tech_stack]))
    traits = [t for t in (facts.seniority, facts.remote_policy, facts.office_city) if t]
    if not (skills or traits):
        return None
    lines = [f"{title} — {company}", ", ".join(traits), ", ".join(skills)]
    return Chunk(ord=ord, section=PROFILE_SECTION, content="\n".join(x for x in lines if x))
