import re

from jobmatcher.domain import (
    MAX_YEARS_REQUIRED,
    ContractType,
    JobFacts,
    RemotePolicy,
    Seniority,
)
from jobmatcher.skills import find_skills

# Possessive `\s*+`: with `\s*\+?\s*` a number before a long blank run was quadratic.
_YEARS_RE = re.compile(
    r"(\d{1,2})\s*+\+?\s*+(?:-\s*+\d{1,2}\s*+)?(?:years?|yrs|let|roky|roků|rok)\b", re.I
)
_CITY_RE = re.compile(
    r"\b(Brno|Prague|Praha|Ostrava|Plzeň|Plzen|Pilsen|Olomouc|Liberec|Zlín|Zlin|Pardubice|"
    r"Hradec Králové|České Budějovice|Jihlava|Ústí nad Labem|Kladno|Opava|Mladá Boleslav|"
    r"Bratislava|Vienna|Berlin|Warsaw)\b",
    re.I,
)
_CITY_NAMES = {"praha": "Prague", "plzen": "Plzeň", "pilsen": "Plzeň", "zlin": "Zlín"}
_SENIORITY_RE: list[tuple[Seniority, re.Pattern[str]]] = [
    # "staff" alone is a level only in engineering titles ("Warehouse Staff" is not one).
    ("staff", re.compile(r"\bstaff\s+(?:\w+\s+)?(?:engineer|developer|scientist|architect)", re.I)),
    ("senior", re.compile(r"\bsenior\b", re.I)),  # not "domov pro seniory"
    ("medior", re.compile(r"\b(?:medior|mid(?:[- ]level)?)\b", re.I)),  # not "Midwife"
    ("junior", re.compile(r"\bjunior\b", re.I)),
]
_ONSITE_RE = re.compile(
    r"\bon[- ]?site\b|\bin[- ]office only\b|práce\s+(?:pouze\s+)?na\s+(?:místě|pracovišti)", re.I
)
_CONTRACT_RE: list[tuple[ContractType, re.Pattern[str]]] = [
    ("freelance", re.compile(r"\bfreelanc\w*", re.I)),
    (
        "contract",
        re.compile(r"\bb2b\s+(?:contract|spolupráce)|\bna\s+ičo\b|živnostensk\w*\s+list", re.I),
    ),
    (
        "employment",
        re.compile(
            r"\bhpp\b|hlavní\w*\s+pracovní\w*\s+poměr|full[- ]time\s+employment|"
            r"permanent\s+(?:contract|position)",
            re.I,
        ),
    ),
]


class HeuristicExtractor:
    async def extract(self, title: str, location: str | None, text: str) -> JobFacts:
        haystack = f"{title}\n{location or ''}\n{text}"
        lowered = haystack.lower()

        years = [
            y for m in _YEARS_RE.finditer(text) if (y := int(m.group(1))) <= MAX_YEARS_REQUIRED
        ]
        seniority = next((level for level, rx in _SENIORITY_RE if rx.search(title)), None)

        remote: RemotePolicy | None = None
        if "hybrid" in lowered:
            remote = "hybrid"
        elif re.search(r"fully remote|100\s*% remote|remote[- ]first|work from anywhere", lowered):
            remote = "remote_global" if "anywhere" in lowered else "remote_region"
        elif "remote" in (location or "").lower():
            remote = "remote_region"
        elif _ONSITE_RE.search(haystack):
            remote = "onsite"

        city = _CITY_RE.search(location or "") or _CITY_RE.search(text)
        city_name = city.group(1) if city else None
        return JobFacts(
            seniority=seniority,
            years_required_min=min(years) if years else None,
            remote_policy=remote,
            office_city=_CITY_NAMES.get(city_name.lower(), city_name) if city_name else None,
            contract_type=next((ct for ct, rx in _CONTRACT_RE if rx.search(haystack)), None),
            tech_stack=find_skills(haystack),
        )
