import time

import pytest

from jobmatcher.skills import canonical_names, canonical_skill, find_skills


def test_every_canonical_name_is_its_own_canonical_form() -> None:
    assert [n for n in canonical_names() if canonical_skill(n) != n] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Řidičský průkaz sk. C+E", ["driving licence ce"]),
        ("ŘP sk. B a C", ["driving licence b", "driving licence c"]),
        ("Driving licence category B, at least 2 years", ["driving licence b"]),
        ("Category C licence", ["driving licence c"]),
        ("řidičský průkaz a praxe", []),  # "a" is a conjunction, not a category
    ],
)
def test_driving_licence_categories(text: str, expected: list[str]) -> None:
    assert find_skills(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Platný průkaz na VZV, práce s ručním skenerem a WMS",
            {"forklift", "barcode scanner", "wms"},
        ),
        (
            "Osvědčení dle vyhlášky 50/1978 Sb., čtení elektrotechnických výkresů",
            {"vyhláška 50", "technical drawings"},
        ),
        ("Zdravotní průkaz, znalost HACCP", {"food handler certificate", "haccp"}),
        ("Atestace z vnitřního lékařství", {"atestace"}),
        ("bez odborného dohledu", {"nursing registration"}),
        ("profesní průkaz (kód 95) a karta řidiče, ADR", {"code 95", "tachograph card", "adr"}),
        ("pokročilá znalost Excelu, podvojné účetnictví", {"excel", "accounting"}),
        ("Obsluha pokladny", {"cash register"}),
        ("first aid certificate", {"first aid"}),
    ],
)
def test_finds_skills_of_any_occupation(text: str, expected: set[str]) -> None:
    assert set(find_skills(text)) == expected


def test_no_false_skills_in_common_words() -> None:
    assert find_skills("excellent attitude, ready to go and help, domov pro seniory") == []


def test_go_the_language_is_still_found() -> None:
    assert find_skills("Go, gRPC") == ["go"]
    assert find_skills("Golang Developer") == ["go"]


@pytest.mark.parametrize(
    ("name", "canonical"),
    [
        ("řidičský průkaz skupiny c", "driving licence c"),
        ("ŘP C+E", "driving licence ce"),
        ("průkaz na VZV", "forklift"),
        ("forklift licence", "forklift"),
        ("Excel", "excel"),
        ("zdravotní průkaz", "food handler certificate"),
        ("django rest framework", None),  # mentions django but is a different skill
        ("driving licence b, c", None),  # two skills, not one
        ("lékař", None),
    ],
)
def test_canonical_skill(name: str, canonical: str | None) -> None:
    assert canonical_skill(name) == canonical


@pytest.mark.parametrize("blank", ["\n", "\n \t"], ids=repr)
def test_a_licence_word_before_a_long_blank_run_is_read_in_linear_time(blank: str) -> None:
    # A failed match after adjacent `\s*` tried every split of the run: 9,000 took 5 s.
    started = time.perf_counter()
    assert find_skills("Řidičský průkaz" + blank * 20_000 + "x") == []
    assert time.perf_counter() - started < 1.0
    assert find_skills("Řidičský průkaz" + blank * 20_000 + "sk. C") == ["driving licence c"]
