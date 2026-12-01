import pytest

from jobmatcher.search.cities import city_names, fold, in_city


def test_fold_drops_case_and_czech_diacritics() -> None:
    assert fold("Žďár nad Sázavou, ČESKÉ Budějovice") == "zdar nad sazavou, ceske budejovice"


@pytest.mark.parametrize("city", ["Prague", "praha", "PRAHA ", "Prag", "Praze"])
def test_every_form_of_a_known_city_gives_all_its_names(city: str) -> None:
    assert city_names(city) == ("Praha", "Prague", "Prag")


def test_city_written_without_diacritics_is_known() -> None:
    assert city_names("Plzen") == ("Plzeň", "Pilsen")
    assert city_names("Usti nad Labem") == ("Ústí nad Labem", "Aussig")


def test_locative_is_recognised_but_never_searched_for() -> None:
    assert city_names("Brně") == ("Brno", "Brünn")


def test_unknown_city_is_searched_for_as_given() -> None:
    assert city_names("Kolín") == ("Kolín",)


@pytest.mark.parametrize(
    ("location", "city"),
    [("Prague 5, Czechia", "Praha"), ("Plzeň - Doubravka", "plzen"), ("BRNO", "Brno")],
)
def test_location_in_city(location: str, city: str) -> None:
    assert in_city(location, city)


def test_location_in_another_city() -> None:
    assert not in_city("Brno", "Praha")
    assert not in_city("Ostrava", "Ostrov")
