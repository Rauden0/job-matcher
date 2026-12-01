import pytest
from extraction_metrics import (
    SetScore,
    field_matches,
    normalize_city,
    normalize_tech,
    set_score,
)


def test_scalar_must_match_exactly() -> None:
    assert field_matches("hybrid", "hybrid")
    assert not field_matches("hybrid", "onsite")
    assert not field_matches(3, None)


def test_list_accepts_any_listed_value() -> None:
    assert field_matches([None, "medior"], None)
    assert field_matches([None, "medior"], "medior")
    assert not field_matches([None, "medior"], "senior")


def test_strings_compare_case_insensitively() -> None:
    assert field_matches("Brno", "brno")


def test_city_ignores_country_and_czech_names() -> None:
    assert normalize_city("Prague, Czechia") == normalize_city("Praha")
    assert normalize_city(None) is None


def test_tech_names_are_normalized() -> None:
    assert normalize_tech(["Golang", " Postgres ", "K8s", ""]) == {"go", "postgresql", "kubernetes"}


def test_czech_and_english_skill_names_are_folded() -> None:
    assert normalize_tech(["Řidičský průkaz  skupiny C", "průkaz na VZV", "HACCP"]) == {
        "driving licence c",
        "forklift",
        "haccp",
    }
    assert normalize_city("Plzen") == normalize_city("Plzeň, Czechia")


@pytest.mark.parametrize(
    ("expected", "actual", "score"),
    [
        (set(), set(), SetScore(1.0, 1.0, 1.0)),
        ({"python"}, {"python"}, SetScore(1.0, 1.0, 1.0)),
        ({"python", "sql"}, {"python"}, SetScore(1.0, 0.5, 2 / 3)),
        ({"python"}, {"python", "kubernetes"}, SetScore(0.5, 1.0, 2 / 3)),
        (set(), {"kubernetes"}, SetScore(0.0, 1.0, 0.0)),
        ({"python"}, set(), SetScore(1.0, 0.0, 0.0)),
    ],
)
def test_set_score(expected: set[str], actual: set[str], score: SetScore) -> None:
    assert set_score(expected, actual) == pytest.approx(score)
