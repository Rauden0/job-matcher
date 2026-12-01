import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.domain import MAX_YEARS_REQUIRED, ContractType, RemotePolicy, Seniority
from jobmatcher.search.cities import city_names
from jobmatcher.search.embeddings import Embedder
from jobmatcher.skills import canonical_skill

RRF_K = 60
CANDIDATES = 50
# Nearest chunks fetched to fill CANDIDATES distinct jobs: a long posting has several chunks
# near the query and would otherwise take several of the vector list's slots.
VECTOR_CHUNKS = 4 * CANDIDATES
# Keyword lists only contribute their strongest matches: their long tails (any posting that
# shares one common word) mostly add noise to the fusion.
KEYWORD_CANDIDATES = 10
LOCAL_BOOST = 1.0 / (RRF_K + 1)
# Per-list RRF weights, kept as a tuning knob for eval/run_retrieval.py. On the current golden
# set equal weights score best (see README), so they are all 1.
WEIGHTS = {"vector": 1.0, "fulltext": 1.0, "title": 1.0}
# Contract limits of `exclude`, the deal-breakers: how many terms and how long each may be.
MAX_EXCLUDE_TERMS = 20
MAX_EXCLUDE_TERM_CHARS = 50

Mode = Literal["hybrid", "vector", "fulltext"]
ExcludeTerm = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_EXCLUDE_TERM_CHARS)
]

# An HNSW scan returns at most ef_search rows (default 40), whatever the LIMIT, and filters
# only the rows it returned: without an iterative scan (pgvector >= 0.8) closed jobs,
# duplicates and filtered-out postings would use up the vector list.
_HNSW_SETTINGS = """
    SELECT set_config('hnsw.ef_search', :ef, true),
           (SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)
            FROM pg_extension
            WHERE extname = 'vector'
              AND string_to_array(extversion, '.')::int[] >= ARRAY[0, 8])
"""


class SearchFilters(BaseModel):
    # Enumerated values end up in the tool's JSON schema, so the model sees exactly what is
    # allowed instead of guessing (small local models otherwise invent values).
    remote_policy: list[RemotePolicy] | None = Field(
        default=None, description="Accept jobs with any of these remote policies"
    )
    city: str | None = Field(
        default=None,
        description="Office city, e.g. Brno. Remote jobs always pass this filter, so for "
        "'in Brno or remote' set only city and leave remote_policy empty.",
    )
    max_years_required: int | None = Field(default=None, ge=0)
    seniority: list[Seniority] | None = None
    contract_type: list[ContractType] | None = None
    tech: list[str] | None = Field(
        default=None,
        description="At least one of these skills, tools, licences or qualifications as "
        "extracted (lowercase, e.g. python, forklift, driving licence c, haccp)",
    )
    # Left out of the JSON schema, so the chat agent's search tool (SearchJobsInput extends this
    # model) does not offer it: what the model is shown changes only with an agent eval run.
    exclude: SkipJsonSchema[list[ExcludeTerm] | None] = Field(
        default=None, max_length=MAX_EXCLUDE_TERMS
    )


class HitFit(BaseModel):
    """How the job fits the caller's CV, as the chat agent's search tool reports it."""

    missing_required: list[str]
    years_gap: float | None


class SearchHit(BaseModel):
    job_id: int
    title: str
    company: str
    location: str | None
    url: str
    seniority: str | None
    years_required_min: int | None
    remote_policy: str | None
    snippet: str
    score: float
    # Only with a CV; left out of the response rather than sent as null.
    fit: HitFit | None = Field(default=None, exclude_if=lambda fit: fit is None)


# /jobs/search returns this much of the best chunk (the web shows two lines of it); the whole
# chunk is ~2,000 characters and would make most of a cached response's memory.
SNIPPET_CHARS = 400


def short_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Cut at the last word boundary before `limit`, marked with an ellipsis."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + "…"


def with_short_snippets(hits: list[SearchHit]) -> list[SearchHit]:
    return [h.model_copy(update={"snippet": short_snippet(h.snippet)}) for h in hits]


# Extracted cities vary ("Brno", "Brno, Czech Republic", "Prague", "Praha 5"), so a posting is
# in the city when its folded office city or location contains one of the city's names, folded
# by the same function. The names are folded once per query (an InitPlan), not per row.
_IN_CITY = (
    "j.location_key LIKE ANY (ARRAY("
    "SELECT '%' || lower(public.immutable_unaccent(c.city)) || '%'"
    " FROM unnest(CAST(:city_names AS text[])) AS c(city)))"
)


_NOT_AN_INTERNSHIP = r"j.title !~* '\m(intern|internship|trainee|stáž|stážista|graduate)\M'"


def escape_like(value: str) -> str:
    """A user's `%` or `_` matches itself, not any text."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _filter_sql(filters: SearchFilters, params: dict[str, object], strict: bool = False) -> str:
    # A duplicate of another open posting (see repository.assign_canonical) is hidden.
    clauses = ["j.status = 'open'", "j.canonical_job_id IS NULL"]
    if filters.remote_policy:
        # Unknown policy is kept, as for the other filters: many postings never state it.
        unknown_ok = "" if strict else "j.remote_policy IS NULL OR "
        clauses.append(f"({unknown_ok}j.remote_policy = ANY(:remote_policy))")
        params["remote_policy"] = filters.remote_policy
    if filters.city:
        # A remote job is acceptable whatever its office city.
        remote_ok = "" if strict else " OR j.remote_policy LIKE 'remote%'"
        clauses.append(f"({_IN_CITY}{remote_ok})")
        params["city_names"] = [escape_like(name) for name in city_names(filters.city)]
    if filters.max_years_required is not None:
        clauses.append("(j.years_required_min IS NULL OR j.years_required_min <= :max_years)")
        # No stored value is higher, and asyncpg rejects an int beyond the column's range.
        params["max_years"] = min(filters.max_years_required, MAX_YEARS_REQUIRED)
    if filters.seniority:
        clauses.append("(j.seniority IS NULL OR j.seniority = ANY(:seniority))")
        params["seniority"] = filters.seniority
        if "junior" not in filters.seniority:
            # Internships and graduate programmes sit below junior and rarely state a level, so
            # a filter that leaves out junior would let them through the NULL case. One that
            # takes junior (as "all levels" does) keeps them.
            clauses.append(_NOT_AN_INTERNSHIP)
    if filters.contract_type:
        clauses.append("(j.contract_type IS NULL OR j.contract_type = ANY(:contract_type))")
        params["contract_type"] = filters.contract_type
    if filters.tech:
        clauses.append("j.tech_stack && :tech")
        # Stored names are canonical ("forklift"), callers may write "průkaz na VZV".
        params["tech"] = [canonical_skill(t) or t.lower() for t in filters.tech]
    if filters.exclude and (excluded := _exclude_sql(filters.exclude, params)):
        clauses.append(excluded)
    return " AND ".join(clauses)


# The 'simple' text-search config keeps every word, so stop words would match almost every
# posting and turn the keyword lists into noise (Czech "a", "z", "na", English "and", "with").
_QUERY_STOPWORDS = {
    "and",
    "the",
    "with",
    "for",
    "from",
    "that",
    "this",
    "jobs",
    "job",
    "work",
    "role",
    "pro",
    "nebo",
    "jako",
    "které",
    "který",
    "která",
    "práce",
    "práci",
    "pozice",
    "chci",
    "hledám",
    "najdi",
    "mám",
    "jsem",
    "být",
    "jen",
    "jak",
    "aby",
    "při",
    "přes",
    "pod",
}


# Words under three characters are mostly noise ("na", "of"), so only these are searched. The
# 'simple' config reads "C#" and "C++" as "c", and "IT" or "Go" like the English words, so a
# match also needs the text to spell the term as this regular expression does.
_SHORT_TERMS = {
    "ai": r"\m(AI|Ai|ai)\M",
    "bi": r"\mBI\M",
    "c#": r"\m[Cc]#",
    "c++": r"\m[Cc]\+\+",
    "f#": r"\m[Ff]#",
    "go": r"\mGo\M",
    "hr": r"\m(HR|Hr|hr)\M",
    "it": r"\mIT\M",
    "js": r"\m(JS|Js|js)\M",
    "qa": r"\m(QA|Qa|qa)\M",
    "r": r"\mR\M(?!&)",
    "ui": r"\m(UI|Ui|ui)\M",
    "ux": r"\m(UX|Ux|ux)\M",
}


@dataclass(frozen=True, slots=True)
class _Keywords:
    # An OR tsquery; None when no word is left: to_tsquery rejects an empty query.
    words: str | None
    short: tuple[str, ...]


def _keywords(query: str) -> _Keywords:
    lowered = query.lower()
    words = [t for t in re.findall(r"\w+", lowered) if len(t) >= 3 and t not in _QUERY_STOPWORDS]
    short = [t for t in re.findall(r"\w+(?:\+\+|#|&)?", lowered) if t in _SHORT_TERMS]
    return _Keywords(" | ".join(dict.fromkeys(words)) or None, tuple(dict.fromkeys(short)))


# Every chunk carries the posting's title and company (chunking.chunk_posting), so the chunks
# hold all of its indexed text. Folded like title_tsv; this is the job_chunk_folded_tsv index.
_FOLDED_CHUNK = "to_tsvector('simple', public.immutable_unaccent(x.content))"


def _exclude_sql(terms: list[str], params: dict[str, object]) -> str | None:
    """Leaves out every job with a chunk that has one of `terms` as whole words, ignoring case
    and accents: "java" is not in "JavaScript", and a phrase matches only with its words in
    that order, side by side. A short term such as C# also has to be spelled that way, as in
    the keyword lists. A term without a letter or digit matches nothing and is skipped.

    NOT IN, not a correlated NOT EXISTS: the subquery runs once per list from the index and is
    probed as a hash, where an anti-join under the vector list's ORDER BY ... LIMIT would be a
    nested loop that folds every chunk of every candidate again."""
    phrases: list[str] = []
    spelled: list[str] = []
    for i, term in enumerate(dict.fromkeys(terms)):
        if term.lower() in _SHORT_TERMS:
            params[f"exclude_lexeme{i}"] = term.lower().rstrip("#+")
            params[f"exclude_spelling{i}"] = _SHORT_TERMS[term.lower()]
            spelled.append(
                f"({_FOLDED_CHUNK} @@ to_tsquery('simple', :exclude_lexeme{i})"
                f" AND x.content ~ :exclude_spelling{i})"
            )
        elif re.search(r"[^\W_]", term):
            params[f"exclude{i}"] = term
            phrases.append(f"phraseto_tsquery('simple', public.immutable_unaccent(:exclude{i}))")
    matches = [f"{_FOLDED_CHUNK} @@ ({' || '.join(phrases)})"] if phrases else []
    matches += spelled
    if not matches:
        return None
    # job_id is NOT NULL, so NOT IN keeps exactly the jobs the subquery does not name.
    return f"j.id NOT IN (SELECT x.job_id FROM job_chunk x WHERE {' OR '.join(matches)})"


def _keyword_sql(
    keywords: _Keywords,
    params: dict[str, object],
    vector: str,
    content: str,
    words_query: str,
    normalization: int,
) -> dict[str, str]:
    """The `match` condition and `score` of a keyword list over `vector`, the tsvector of
    `content`."""
    matches: list[str] = []
    scores: list[str] = []
    if keywords.words is not None:
        params["tsq"] = keywords.words
        matches.append(f"{vector} @@ {words_query}")
        scores.append(f"ts_rank_cd({vector}, {words_query}, {normalization})")
    for i, term in enumerate(keywords.short):
        params[f"lexeme{i}"] = term.rstrip("#+")
        params[f"spelling{i}"] = _SHORT_TERMS[term]
        lexeme = f"to_tsquery('simple', :lexeme{i})"
        spelled = f"{content} ~ :spelling{i}"
        matches.append(f"({vector} @@ {lexeme} AND {spelled})")
        rank = f"ts_rank_cd({vector}, {lexeme}, {normalization})"
        scores.append(f"CASE WHEN {spelled} THEN {rank} ELSE 0 END")
    return {"match": f"({' OR '.join(matches)})", "score": " + ".join(scores)}


# Distances between vectors of different models mean nothing. NULL: chunks stored before the
# column existed, all made by the model of that time.
_SAME_MODEL = "(c.embedding_model = :embedding_model OR c.embedding_model IS NULL)"


# ORDER BY distance LIMIT stays in its own subquery: a window function over the whole table
# would force a full sort and bypass the HNSW index. Each job then keeps its nearest chunk.
_VECTOR_LIST = """
    (SELECT 'vector' AS list, v.chunk_id, v.job_id,
            row_number() OVER (ORDER BY v.distance) AS rank
     FROM (SELECT DISTINCT ON (n.job_id) n.chunk_id, n.job_id, n.distance
           FROM (SELECT c.id AS chunk_id, c.job_id,
                        c.embedding <=> CAST(:qvec AS vector) AS distance
                 FROM job_chunk c JOIN job j ON j.id = c.job_id
                 WHERE {where} AND {same_model}
                 ORDER BY c.embedding <=> CAST(:qvec AS vector)
                 LIMIT :vector_chunks) n
           ORDER BY n.job_id, n.distance) v
     ORDER BY v.distance
     LIMIT :candidates)
"""

_FULLTEXT_LIST = """
    (SELECT 'fulltext' AS list, f.chunk_id, f.job_id,
            row_number() OVER (ORDER BY f.score DESC, f.job_id) AS rank
     FROM (SELECT DISTINCT ON (c.job_id) c.id AS chunk_id, c.job_id,
                  {score} AS score
           FROM job_chunk c JOIN job j ON j.id = c.job_id
           WHERE {where} AND {match}
           ORDER BY c.job_id, score DESC) f
     ORDER BY f.score DESC, f.job_id
     LIMIT :keyword_candidates)
"""

# Titles are the most precise signal ("Python Developer" vs. a TypeScript job that mentions
# Python once), so title matches form a third ranked list in the fusion. title_tsv is
# unaccented, so "vyvojar" finds "Vývojář". A one-word query ties every title that has the
# word once, however the rank is normalised for length, so the nearer first chunk goes first
# and the id makes the order fixed.
_TITLE_ORDER = (
    "{score} DESC, CASE WHEN {same_model} THEN c.embedding <=> CAST(:qvec AS vector) END, j.id"
)
_TITLE_LIST = f"""
    (SELECT 'title' AS list, c.id AS chunk_id, j.id AS job_id,
            row_number() OVER (ORDER BY {_TITLE_ORDER}) AS rank
     FROM job j JOIN job_chunk c ON c.job_id = j.id AND c.ord = 0
     WHERE {{where}} AND {{match}}
     ORDER BY {_TITLE_ORDER}
     LIMIT :keyword_candidates)
"""

_LISTS = {"vector": _VECTOR_LIST, "fulltext": _FULLTEXT_LIST, "title": _TITLE_LIST}
# Each keyword list's tsvector, the text it was made from, the words' tsquery and the rank's
# length normalisation: 1 divides by the logarithm of the length, so that of two titles with
# the same matches the shorter ranks first.
_KEYWORD_COLUMNS = {
    "fulltext": ("c.tsv", "c.content", "to_tsquery('simple', :tsq)", 0),
    "title": ("j.title_tsv", "j.title", "to_tsquery('simple', immutable_unaccent(:tsq))", 1),
}
_MODE_LISTS: dict[Mode, tuple[str, ...]] = {
    "hybrid": ("vector", "fulltext", "title"),
    "vector": ("vector",),
    "fulltext": ("fulltext",),
}

_FUSED = """
    WITH candidates AS ({ranked}),
    -- RRF per job: each list contributes its best rank for that job.
    per_list AS (
        SELECT list, job_id, min(rank) AS rank FROM candidates GROUP BY list, job_id
    ),
    fused AS (
        SELECT job_id,
               sum(CASE list WHEN 'vector' THEN CAST(:w_vector AS float8)
                             WHEN 'fulltext' THEN CAST(:w_fulltext AS float8)
                             ELSE CAST(:w_title AS float8) END / (:rrf_k + rank)) AS score
        FROM per_list GROUP BY job_id
    ),
    -- The snippet is the job's best-ranked chunk.
    snippet AS (
        SELECT DISTINCT ON (job_id) job_id, chunk_id
        FROM candidates ORDER BY job_id, rank, list
    ),
    best AS (
        SELECT f.job_id, s.chunk_id, f.score
        FROM fused f JOIN snippet s USING (job_id)
    )
    SELECT j.id AS job_id, j.title, j.company, j.location_raw AS location, j.url,
           j.seniority, j.years_required_min, j.remote_policy,
           c.content AS snippet, b.score + {local_boost} AS score
    FROM best b
    JOIN job j ON j.id = b.job_id
    JOIN job_chunk c ON c.id = b.chunk_id
    ORDER BY score DESC, j.id
    LIMIT :k
"""


def _local_boost(filters: SearchFilters, params: dict[str, object]) -> str:
    """With a city filter, remote jobs from anywhere also pass; postings actually in that city
    get a boost worth about one first-place rank so they are not buried by remote ones."""
    if not filters.city:
        return "0"
    params["local_boost"] = LOCAL_BOOST
    return f"CASE WHEN {_IN_CITY} THEN CAST(:local_boost AS float8) ELSE 0.0 END"


async def _statement(
    embedder: Embedder, query: str, filters: SearchFilters, k: int, mode: Mode, strict: bool
) -> tuple[str, dict[str, object]] | None:
    """The fused query and its parameters; None when the mode has no list for the query."""
    keywords = _keywords(query)
    searchable = keywords.words is not None or bool(keywords.short)
    lists = [name for name in _MODE_LISTS[mode] if name == "vector" or searchable]
    if not lists:
        return None
    params: dict[str, object] = {
        "k": k,
        "candidates": CANDIDATES,
        "vector_chunks": VECTOR_CHUNKS,
        "keyword_candidates": KEYWORD_CANDIDATES,
        "rrf_k": RRF_K,
        **{f"w_{name}": weight for name, weight in WEIGHTS.items()},
    }
    where = _filter_sql(filters, params, strict)
    if "vector" in lists:
        params["qvec"] = str(await embedder.embed_query(query))
        params["embedding_model"] = embedder.model_name
    ranked: list[str] = []
    for name in lists:
        columns = _KEYWORD_COLUMNS.get(name)
        keyword_sql = _keyword_sql(keywords, params, *columns) if columns else {}
        ranked.append(_LISTS[name].format(where=where, same_model=_SAME_MODEL, **keyword_sql))
    sql = _FUSED.format(
        ranked=" UNION ALL ".join(ranked), local_boost=_local_boost(filters, params)
    )
    return sql, params


async def search_jobs(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    filters: SearchFilters | None = None,
    k: int = 10,
    mode: Mode = "hybrid",
    strict: bool = False,
) -> list[SearchHit]:
    """`strict` returns only jobs known to be where the filters ask: a city filter no longer
    admits remote jobs from elsewhere, nor a work-mode filter jobs that do not state one."""
    statement = await _statement(embedder, query, filters or SearchFilters(), k, mode, strict)
    if statement is None:
        return []
    sql, params = statement
    if "qvec" in params:
        await session.execute(text(_HNSW_SETTINGS), {"ef": str(VECTOR_CHUNKS)})
    rows = (await session.execute(text(sql), params)).mappings().all()
    return [SearchHit(**{**row, "score": float(row["score"])}) for row in rows]
