from collections.abc import Iterable
from dataclasses import dataclass

from jobmatcher.skills import canonical_skill

TECH_ALIASES = {
    "golang": "go",
    "postgres": "postgresql",
    "node": "node.js",
    "nodejs": "node.js",
    "k8s": "kubernetes",
    "drf": "django rest framework",
    "rest api": "rest",
    "rest apis": "rest",
    "ms sql": "mssql",
    "sql server": "mssql",
}
CITY_ALIASES = {"praha": "prague", "plzen": "plzeň", "pilsen": "plzeň", "zlin": "zlín"}


def normalize_tech(names: Iterable[str]) -> set[str]:
    """Lowercase, with known spellings of one skill folded into one name, including Czech and
    English forms of licences and certificates ("průkaz na VZV" -> "forklift")."""
    cleaned = (" ".join(name.lower().split()) for name in names)
    return {TECH_ALIASES.get(name) or canonical_skill(name) or name for name in cleaned if name}


def normalize_city(city: object) -> object:
    if not isinstance(city, str):
        return city
    name = city.split(",")[0].strip().lower()
    return CITY_ALIASES.get(name, name)


def field_matches(expected: object, actual: object) -> bool:
    """`expected` is one value, or a list of acceptable values for an ambiguous posting."""
    accepted = expected if isinstance(expected, list) else [expected]
    return any(_same(value, actual) for value in accepted)


def _same(expected: object, actual: object) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.casefold() == actual.casefold()
    return expected == actual


@dataclass(frozen=True)
class SetScore:
    precision: float
    recall: float
    f1: float


def set_score(expected: set[str], actual: set[str]) -> SetScore:
    if not expected and not actual:
        return SetScore(1.0, 1.0, 1.0)
    true_positives = len(expected & actual)
    precision = true_positives / len(actual) if actual else 1.0
    recall = true_positives / len(expected) if expected else 1.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return SetScore(precision, recall, f1)
