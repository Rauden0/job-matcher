import re

_SOFTWARE = [
    "python",
    "fastapi",
    "django",
    "flask",
    "sqlalchemy",
    "pydantic",
    "asyncio",
    "celery",
    "postgresql",
    "mysql",
    "mongodb",
    "redis",
    "timescaledb",
    "elasticsearch",
    "opensearch",
    "rabbitmq",
    "kafka",
    "docker",
    "kubernetes",
    "terraform",
    "aws",
    "gcp",
    "azure",
    "airflow",
    "dbt",
    "spark",
    "databricks",
    "snowflake",
    "rust",
    "typescript",
    "react",
    "java",
    "c++",
    "pytorch",
    "langchain",
    "langgraph",
]

# Canonical name -> regex (case-insensitive, matched on word boundaries).
_PATTERNS: dict[str, str] = {
    **{name: re.escape(name) for name in _SOFTWARE},
    # "go" is also an English verb: only the language when capitalised and written as one
    # ("Go, gRPC", "Go developer").
    "go": r"golang|(?-i:Go)(?=\s*[,/)]|\s+(?:developer|engineer|programming|language|and)\b)",
    # healthcare and social care
    "medical degree": r"medical\s+degree|(?:vysokoškolské\s+|vš\s+)?(?:vzdělání\s+v\s+oboru\s+)?"
    r"všeobecné\w*\s+lékařství|mudr\.?",
    "atestace": r"atestac\w*|specialist\s+(?:attestation|certification)|board\s+certification",
    "nursing registration": r"(?:osvědčení\s+k\s+výkonu\s+zdravotnického\s+povolání\s+)?"
    r"bez\s+(?:přímého\s+)?odborného\s+dohledu|nursing\s+registration|"
    r"registered\s+nurse\s+licen[cs]e",
    "social care qualification": r"(?:kvalifikační\w*\s+)?kurz\w*\s+(?:pro\s+)?pracovník\w*\s+"
    r"v\s+sociálních\s+službách|social\s+care\s+qualification|care\s+certificate",
    "first aid": r"first\s+aid|první\w*\s+pomo\w*",
    # food and gastro
    "haccp": r"haccp",
    "food handler certificate": r"zdravotní\w*\s+průkaz\w*|potravinářsk\w*\s+průkaz\w*|"
    r"food\s+(?:handler\w*|hygiene)\s+certificate",
    # transport and warehouse (driving licences are matched separately, see _LICENCE_RE)
    "adr": r"adr(?:\s+(?:certifikát|osvědčení|průkaz|certificate|licen[cs]e))?|"
    r"(?:osvědčení|průkaz|certifikát)\s+adr",
    "code 95": r"(?:profesní\w*\s+průkaz\w*|kód\w*\s*95|code\s*95|driver\s+cpc)"
    r"(?:\s*\(\s*kód\s*95\s*\))?",
    "tachograph card": r"kart[ayu]\s+řidiče|kart[ayu]\s+do\s+tachografu|tachograph\s+card|"
    r"driver\s+card",
    "forklift": r"(?:průkaz\w*|oprávnění|osvědčení)\s+(?:na\s+|pro\s+|k\s+)?"
    r"(?:vzv|vysokozdvižn\w*\s+vozík\w*)|vzv|vysokozdvižn\w*\s+vozík\w*|"
    r"forklift(?:\s+(?:licen[cs]e|certificate|truck\w*|operator))?",
    "barcode scanner": r"ruční\w*\s+(?:skener|čtečk)\w*|čtečk\w*\s+čárových\s+kódů|"
    r"(?:barcode|rf|handheld)\s+scanner\w*(?:\s+app)?",
    "wms": r"wms|warehouse\s+management\s+system\w*",
    # trades
    "vyhláška 50": r"vyhl(?:áš\w*|\.)\s*(?:č\.\s*)?50(?:/1978)?(?:\s*sb\.?)?|"
    r"decree\s+(?:no\.\s*)?50(?:/1978)?",
    "výuční list": r"výuční\w*\s+list\w*|vyučen\w*|vocational\s+certificate|apprenticeship",
    "technical drawings": r"(?:technick|elektrotechnick|stavební|strojní)\w*\s+výkres\w*|"
    r"čtení\s+výkres\w*|technical\s+drawings?|wiring\s+diagrams?|blueprints?",
    "welding": r"svářečsk\w*\s+průkaz\w*|svař\w*|weld(?:ing|er)?(?:\s+certificate)?",
    # office, finance and administration
    "excel": r"(?:ms\s+|microsoft\s+)?excel(?:u|em)?",
    "ms office": r"ms\s+office|microsoft\s+office|office\s+365|microsoft\s+365",
    "accounting": r"(?:podvojn\w*\s+)?účetnictví|accounting|bookkeeping",
    "payroll": r"mzdov\w*\s+(?:účetnictví|agend\w*)|zpracování\s+mezd|payroll",
    "vat": r"dph|vat",
    "sap": r"sap(?:\s+(?:fi|co|mm|sd|wm|ewm|hana))?",
    "money s5": r"money\s*s5",
    # education
    "teaching qualification": r"pedagogick\w*\s+(?:způsobilost\w*|vzdělání|kvalifikac\w*|"
    r"minim\w*)|(?:odborn\w*\s+)?kvalifikac\w*\s+učitel\w*|"
    r"teaching\s+(?:qualification|certificate|licen[cs]e)|qualified\s+teacher\s+status|pgce",
    "tefl": r"tefl(?:\s+certificate)?",
    "celta": r"celta",
    # retail and facility
    "cash register": r"(?:obsluh\w*|práce\s+s)\s+pokladn\w*|pokladní\w*\s+systém\w*|"
    r"cash\s+register|pos\s+system",
    "floor scrubber": r"podlahov\w*\s+myc\w*\s+stroj\w*|(?:floor\s+)?scrubber(?:\s+dryer)?",
}
_BOUNDED = r"(?<![\w+])(?:{})(?![\w+])"
_SEARCH = {name: re.compile(_BOUNDED.format(p), re.I) for name, p in _PATTERNS.items()}
_FULL = {name: re.compile(pattern, re.I) for name, pattern in _PATTERNS.items()}

# Driving licence categories: B (car), C (truck), CE (truck with trailer), D (bus), C1, D1.
# Whitespace is possessive (`\s*+`): with adjacent `\s*` around optional tokens, a licence
# word before a long blank run was quadratic.
_CAT = r"c\s*+\+\s*+e|ce|c1|d1|[bcd]"
_CATS = rf"(?:{_CAT})(?:\s*+(?:,|/|&|a|and)\s*+(?:{_CAT}))*"
_CAT_WORD = r"(?:sk(?:upin\w*|\.)?|category|cat\.?|kat\.?)"
_LICENCE = (
    r"(?:řidičsk\w*\s+(?:průkaz|oprávnění)\w*|řp|řidičák\w*|driv(?:ing|er'?s)\s+licen[cs]e)"
    rf"\s*+\(?\s*+(?:{_CAT_WORD}\s*+)?(?P<a>{_CATS})\)?"
    rf"|{_CAT_WORD}\s*+(?P<b>{_CATS})\s++(?:driving\s++)?licen[cs]e"
)
_LICENCE_RE = re.compile(_BOUNDED.format(_LICENCE), re.I)
_LICENCE_FULL = re.compile(_LICENCE, re.I)
_CAT_RE = re.compile(rf"(?<![\w+])(?:{_CAT})(?![\w+])", re.I)


def _categories(match: re.Match[str]) -> list[str]:
    cats = match["a"] or match["b"]
    return [re.sub(r"[\s+]", "", c).lower() for c in _CAT_RE.findall(cats)]


def find_skills(text: str) -> list[str]:
    """Canonical names of the vocabulary skills mentioned in a text, in vocabulary order."""
    found = [name for name, rx in _SEARCH.items() if rx.search(text)]
    for match in _LICENCE_RE.finditer(text):
        found += [f"driving licence {c}" for c in _categories(match)]
    return list(dict.fromkeys(found))


def canonical_skill(name: str) -> str | None:
    """The canonical name when the whole string is one vocabulary skill written in any of its
    forms ("průkaz na VZV" -> "forklift"), else None. Longer phrases that merely mention a
    skill ("django rest framework") are left alone."""
    name = " ".join(name.split())
    if name.lower() in _PATTERNS:
        return name.lower()
    licence = _LICENCE_FULL.fullmatch(name)
    if licence:
        cats = _categories(licence)
        return f"driving licence {cats[0]}" if len(cats) == 1 else None
    for canonical, rx in _FULL.items():
        if rx.fullmatch(name):
            return canonical
    return None


def canonical_names() -> list[str]:
    return list(_PATTERNS)
