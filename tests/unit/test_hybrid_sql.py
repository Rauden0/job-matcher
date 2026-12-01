import re

import pytest

from jobmatcher.agent.tools import SearchJobsInput
from jobmatcher.search.hybrid import _SHORT_TERMS, SearchFilters, _filter_sql, _keywords


def test_keywords_dedupe_and_strip_punctuation() -> None:
    keywords = _keywords("Python, remote! python backend")
    assert keywords.words == "python | remote | backend"
    assert keywords.short == ()
    assert _keywords("!!! na of jobs").words is None


def test_short_terms_are_kept_apart_from_words() -> None:
    keywords = _keywords("IT, QA or c# / C++ and R&D in R")
    assert keywords.words is None
    assert keywords.short == ("it", "qa", "c#", "c++", "r")


@pytest.mark.parametrize(
    ("term", "text", "spelled"),
    [
        ("it", "IT support", True),
        ("it", "make it work", False),
        ("c#", "C# developer", True),
        ("c#", "C++ developer", False),
        ("r", "Python or R.", True),
        ("r", "R&D engineer", False),
    ],
)
def test_short_term_spelling(term: str, text: str, spelled: bool) -> None:
    # Postgres writes word boundaries \m and \M; both are \b to Python.
    pattern = _SHORT_TERMS[term].replace(r"\m", r"\b").replace(r"\M", r"\b")
    assert bool(re.search(pattern, text)) is spelled


def test_filter_sql_binds_every_value() -> None:
    params: dict[str, object] = {}
    sql = _filter_sql(
        SearchFilters(
            remote_policy=["remote_region"],
            city="Brno",
            max_years_required=3,
            seniority=["medior"],
            tech=["Python", "průkaz na VZV"],
        ),
        params,
    )
    assert "Brno" not in sql  # values are bound, never interpolated
    assert params == {
        "remote_policy": ["remote_region"],
        "city_names": ["Brno", "Brünn"],
        "max_years": 3,
        "seniority": ["medior"],
        "tech": ["python", "forklift"],
    }


def test_city_filter_looks_for_every_name_of_the_city() -> None:
    params: dict[str, object] = {}
    _filter_sql(SearchFilters(city="prague"), params)
    assert params == {"city_names": ["Praha", "Prague", "Prag"]}


def test_strict_work_mode_filter_drops_jobs_that_do_not_state_one() -> None:
    filters = SearchFilters(remote_policy=["remote_region"])
    assert "j.remote_policy IS NULL" in _filter_sql(filters, {})
    assert "j.remote_policy IS NULL" not in _filter_sql(filters, {}, strict=True)


def test_like_wildcards_in_a_city_are_escaped() -> None:
    params: dict[str, object] = {}
    _filter_sql(SearchFilters(city="B_no%"), params)
    assert params == {"city_names": ["B\\_no\\%"]}


INTERNSHIP_TITLES = "intern|internship|trainee"


def test_all_levels_keep_internships() -> None:
    every_level = SearchFilters(seniority=["junior", "medior", "senior", "staff"])
    assert INTERNSHIP_TITLES not in _filter_sql(every_level, {})


def test_a_junior_filter_keeps_internships() -> None:
    assert INTERNSHIP_TITLES not in _filter_sql(SearchFilters(seniority=["junior"]), {})


def test_a_filter_above_junior_drops_internships() -> None:
    sql = _filter_sql(SearchFilters(seniority=["medior", "senior"]), {})
    assert INTERNSHIP_TITLES in sql
    assert "j.seniority IS NULL" in sql


def test_no_filters_only_open_jobs_without_duplicates() -> None:
    sql = _filter_sql(SearchFilters(), {})
    assert sql == "j.status = 'open' AND j.canonical_job_id IS NULL"


OPEN_ONLY = "j.status = 'open' AND j.canonical_job_id IS NULL"


def test_exclude_binds_every_term_and_spells_short_ones() -> None:
    params: dict[str, object] = {}
    sql = _filter_sql(SearchFilters(exclude=["Noční směny", "C#", "agentura"]), params)
    assert "směny" not in sql and "agentura" not in sql
    assert sql.startswith(f"{OPEN_ONLY} AND j.id NOT IN (SELECT x.job_id FROM job_chunk x")
    assert params == {
        "exclude0": "Noční směny",
        "exclude_lexeme1": "c",
        "exclude_spelling1": _SHORT_TERMS["c#"],
        "exclude2": "agentura",
    }
    # One tsquery for all the words and phrases, so the index is searched once for them.
    assert sql.count("phraseto_tsquery") == 2
    assert sql.count(" @@ (phraseto_tsquery") == 1


def test_exclude_terms_without_a_letter_or_digit_add_nothing() -> None:
    params: dict[str, object] = {}
    assert _filter_sql(SearchFilters(exclude=["!!!", "--", "__"]), params) == OPEN_ONLY
    assert params == {}


@pytest.mark.parametrize("exclude", [[""], ["  "], ["x" * 51], [f"t{i}" for i in range(21)]])
def test_exclude_is_bounded(exclude: list[str]) -> None:
    with pytest.raises(ValueError):
        SearchFilters(exclude=exclude)


def test_the_agents_search_tool_does_not_offer_exclude() -> None:
    assert "exclude" not in SearchJobsInput.model_json_schema()["properties"]
