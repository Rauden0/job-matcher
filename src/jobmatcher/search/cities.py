import unicodedata

# Every name a posting may give one of the main Czech cities: Czech, English and the German
# exonyms international employers use. The second tuple holds the locative a Czech message uses
# ("v Brně"); it is recognised in a query but never searched for, because it also occurs inside
# other names ("Brněnská").
_CITIES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("Praha", "Prague", "Prag"), ("Praze",)),
    (("Brno", "Brünn"), ("Brně",)),
    (("Ostrava", "Ostrau"), ("Ostravě",)),
    (("Plzeň", "Pilsen"), ("Plzni",)),
    (("Olomouc", "Olmütz"), ("Olomouci",)),
    (("Liberec", "Reichenberg"), ("Liberci",)),
    (("České Budějovice", "Budweis"), ("Českých Budějovicích",)),
    (("Hradec Králové", "Königgrätz"), ("Hradci Králové",)),
    (("Ústí nad Labem", "Aussig"), ()),
    (("Pardubice",), ("Pardubicích",)),
    (("Zlín",), ("Zlíně",)),
    (("Karlovy Vary", "Karlsbad", "Carlsbad"), ("Karlových Varech",)),
)


def fold(text: str) -> str:
    """Lowercase without diacritics: "Plzeň" and "PLZEN" both become "plzen"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


_NAMES_BY_FORM = {
    fold(form): names for names, locatives in _CITIES for form in (*names, *locatives)
}


def city_names(city: str) -> tuple[str, ...]:
    """The names to look for in a posting's location: every name of a known city, otherwise the
    city as given."""
    return _NAMES_BY_FORM.get(fold(city.strip()), (city,))


def in_city(location: str, city: str) -> bool:
    folded = fold(location)
    return any(fold(name) in folded for name in city_names(city))
