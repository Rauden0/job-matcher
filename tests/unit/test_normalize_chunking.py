import time

import pytest

from jobmatcher.domain import Chunk, JobFacts, RawPosting, SourceCrawled
from jobmatcher.ingest.chunking import (
    EMBEDDING_WINDOW_TOKENS,
    chunk_posting,
    estimate_tokens,
    model_token_counter,
    profile_chunk,
    token_counter,
)
from jobmatcher.ingest.normalize import (
    LLM_TEXT_LIMIT,
    boilerplate_facts,
    compact_for_llm,
    content_hash,
    html_to_text,
)

HTML = """
<p>We build developer tools.</p>
<h3>What you'll do</h3><ul><li>Build APIs</li><li>Own services</li></ul>
<h3>Requirements</h3><ul><li>3+ years of Python</li><li>PostgreSQL</li></ul>
<h3>Benefits</h3><p>Remote&nbsp;work</p>
"""


def test_html_to_text_keeps_structure() -> None:
    text = html_to_text(HTML)
    assert "## Requirements" in text
    assert "- 3+ years of Python" in text
    assert "Remote work" in text
    assert "\n\n\n" not in text


def test_content_hash_ignores_whitespace_and_case() -> None:
    a = content_hash("Dev", "Brno", "Python  rocks")
    assert a == content_hash("dev", "brno", "python rocks")
    assert content_hash("Dev", "Brno", "Python") != content_hash("Dev", "Prague", "Python")


def test_czech_sections_are_labelled() -> None:
    text = (
        "Úklid kanceláří.\nCo budete dělat:\n- úklid\nPožadujeme:\n- spolehlivost\n"
        "Nabízíme:\n- HPP, mzda 30 000 Kč"
    )
    sections = [c.section for c in chunk_posting("Uklízeč", "Čistý Dům", text)]
    # A benefits section is embedded only through its pay and work-mode lines.
    assert sections == ["about", "responsibilities", "requirements", "benefits"]


def test_chunks_are_labelled_by_section() -> None:
    chunks = chunk_posting("Python Engineer", "Acme", html_to_text(HTML))
    sections = [c.section for c in chunks]
    assert sections == ["about", "responsibilities", "requirements", "benefits"]
    assert all(c.content.startswith("Python Engineer — Acme\n") for c in chunks)
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_long_section_is_split() -> None:
    text = "## Requirements\n" + " ".join(["python"] * 800)
    chunks = chunk_posting("T", "C", text)
    assert len(chunks) > 1
    assert {c.section for c in chunks} == {"requirements"}
    assert sum(c.content.count("python") for c in chunks) == 800


CZECH = (
    "Hledáme zkušeného vývojáře, který se postará o údržbu a rozvoj našich interních systémů. "
    "Požadujeme znalost jazyka Python, zkušenosti s databázemi PostgreSQL a schopnost "
    "samostatné práce. Nabízíme stabilní zázemí, příspěvek na stravování a pět týdnů dovolené. "
)
# 350 words of Czech are about 650 multilingual-e5 tokens, past its 512-token window.
CZECH_350_WORDS = " ".join((CZECH * 40).split()[:350])


def test_czech_text_is_split_to_fit_the_window_by_the_estimate() -> None:
    chunks = chunk_posting("Vývojář", "Acme", CZECH_350_WORDS)
    assert len(chunks) > 1
    for chunk in chunks:
        [tokens] = estimate_tokens([f"passage: {chunk.content}"])
        assert tokens + 2 <= EMBEDDING_WINDOW_TOKENS


def test_chunks_are_packed_by_the_given_token_counts() -> None:
    def hundred_each(texts: list[str]) -> list[int]:
        return [100] * len(texts)

    chunks = chunk_posting("T", "C", " ".join(f"w{n}" for n in range(20)), hundred_each)
    # 512 minus the reserve and the 100-token header leaves room for four words.
    assert [len(c.content.split("\n")[1].split()) for c in chunks] == [4, 4, 4, 4, 4]


def test_a_huge_word_is_cut_so_it_cannot_fill_a_chunk() -> None:
    [chunk] = chunk_posting("T", "C", "data:" + "A" * 20_000)
    assert len(chunk.content.split("\n")[1]) == 100


def test_without_the_model_chunks_are_sized_by_the_estimate() -> None:
    assert token_counter("hashing-384") is estimate_tokens


E5 = "intfloat/multilingual-e5-small"


def test_chunks_fit_the_e5_window_by_its_own_tokenizer() -> None:
    count = model_token_counter(E5)
    if count is None:
        pytest.skip(f"{E5} is not downloaded or tokenizers is not installed")
    chunks = chunk_posting(
        "Senior vývojář Python", "Moravská Datová s.r.o.", CZECH_350_WORDS, count
    )
    assert len(chunks) == 2
    for chunk in chunks:
        [tokens] = count([f"passage: {chunk.content}"])
        assert tokens + 2 <= EMBEDDING_WINDOW_TOKENS
    [estimated], [counted] = estimate_tokens([CZECH_350_WORDS]), count([CZECH_350_WORDS])
    assert estimated > counted > EMBEDDING_WINDOW_TOKENS


def test_empty_posting_still_has_one_chunk() -> None:
    assert len(chunk_posting("T", "C", "")) == 1


BOILERPLATE = """
<h3>Requirements</h3><ul><li>Python</li></ul>
<h3>What we offer</h3><ul><li>Free coffee</li><li>Salary 80 000 Kč</li><li>Home office</li></ul>
<h3>About us</h3><p>We have been great since 1990.</p>
<h3>Your profile:</h3><p>Kafka in production</p>
<p>Your personal data are processed according to GDPR.</p>
"""


def test_boilerplate_is_not_chunked_except_pay_and_work_mode() -> None:
    chunks = chunk_posting("T", "C", html_to_text(BOILERPLATE))
    text = "\n".join(c.content for c in chunks)
    assert "coffee" not in text and "1990" not in text and "GDPR" not in text
    assert "80 000 Kč" in text and "Home office" in text
    assert "Kafka in production" in text


def test_profile_chunk_names_seniority_and_skills_once() -> None:
    facts = JobFacts(
        seniority="senior",
        remote_policy="hybrid",
        tech_stack=["python", "kafka"],
        required_skills=["python", "sql"],
    )
    chunk = profile_chunk("Backend Engineer", "Acme", facts, ord=3)
    assert chunk == Chunk(
        3, "profile", "Backend Engineer — Acme\nsenior, hybrid\npython, sql, kafka"
    )


def test_no_profile_chunk_without_facts() -> None:
    assert profile_chunk("T", "C", JobFacts(), ord=0) is None


def test_html_to_text_drops_script_and_style_bodies() -> None:
    html = (
        "<p>Python</p><script>var t = '<p>tracking</p>';</script>"
        "<style>p { color: red }</style><noscript>enable js</noscript><p>Brno</p>"
    )
    assert html_to_text(html) == "Python\n\nBrno"


def test_nul_bytes_are_stripped_before_they_reach_postgres() -> None:
    posting = RawPosting.model_validate_json(
        '{"kind": "greenhouse", "company": "ac\\u0000me", "external_id": "1", "url": "https://x",'
        ' "title": "Dev\\u0000", "location": null, "description_html": "<p>a\\u0000b</p>"}'
    )
    facts = JobFacts(office_city="Br\x00no", tech_stack=["Py\x00thon"])
    assert (posting.company, posting.title) == ("acme", "Dev")
    assert html_to_text(posting.description_html) == "ab"
    assert (facts.office_city, facts.tech_stack) == ("Brno", ["Python"])
    listing = SourceCrawled(kind="k", source="s\x00", external_ids=["1\x00"], complete=True)
    assert (listing.source, listing.external_ids) == ("s", ["1"])


def test_html_to_text_keeps_a_tail_that_ends_in_an_ampersand_word() -> None:
    # The parser holds back text that could still become an entity until it is closed.
    assert html_to_text("<p>Python</p>Team: R&D") == "Python\nTeam: R&D"
    assert html_to_text("AT&T") == "AT&T"


def test_a_long_line_of_numbers_is_checked_for_pay_in_linear_time() -> None:
    # The review timed `_MONEY_RE.search("1 " * 20_000)` at 61 s; chunking and the LLM
    # compaction check every crawled line for pay.
    line = "1 " * 20_000
    started = time.perf_counter()
    assert compact_for_llm(line) == line.strip()[:LLM_TEXT_LIMIT]
    assert boilerplate_facts([line]) == []
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    ("line", "pay"),
    [
        ("Mzda 45 000 Kč měsíčně", True),
        ("Salary: 3.500,50 EUR gross", True),
        ("80k plus bonus", True),
        ("$120,000 a year", False),  # the currency before the number is not recognised
        ("up to 4 000 usd", True),
        (" , 1 200 CZK", True),
        ("50 kids in the group", False),
        ("1 000,- Kč", False),
        ("Team of 12 people", False),
    ],
)
def test_pay_is_recognised_after_a_number(line: str, pay: bool) -> None:
    assert (boilerplate_facts([line]) == [line]) is pay
