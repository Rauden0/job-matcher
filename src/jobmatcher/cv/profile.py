import asyncio
import json
import re
from datetime import date
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, StringConstraints

from jobmatcher.cv.extraction import MAX_ITEM_CHARS, MAX_SKILLS, ExtractedCv, clean_text
from jobmatcher.domain import MAX_EXPERIENCE_YEARS, Seniority
from jobmatcher.errors import BudgetExceeded, ExtractionError, LLMError
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.logs import get_logger
from jobmatcher.search.cities import in_city
from jobmatcher.skills import find_skills

log = get_logger(__name__)

_NOW = r"present|now|current|současnost|dosud|nyní|doposud"
_RANGE_RE = re.compile(
    rf"(?P<m1>\d{{1,2}})[/.](?P<y1>\d{{4}})\s*[-–—]\s*"
    rf"(?:(?P<m2>\d{{1,2}})[/.](?P<y2>\d{{4}})|{_NOW})",
    re.I,
)
# Many CVs outside office jobs give years only: "2016 – 2021 Skladník, Lidl".
_YEAR_RANGE_RE = re.compile(
    rf"(?<![/.\d])(?P<y1>(?:19|20)\d{{2}})\s*[-–—]\s*"
    rf"(?:(?P<y2>(?:19|20)\d{{2}})(?![/\d]|\.\d)|{_NOW})",
    re.I,
)
_LANGUAGES = {
    "english": "English",
    "angličtina": "English",
    "czech": "Czech",
    "čeština": "Czech",
    "german": "German",
    "němčina": "German",
    "slovak": "Slovak",
    "slovenština": "Slovak",
    "russian": "Russian",
    "ruština": "Russian",
    "polish": "Polish",
    "polština": "Polish",
    "french": "French",
    "francouzština": "French",
    "ukrainian": "Ukrainian",
    "ukrajinština": "Ukrainian",
    "spanish": "Spanish",
    "španělština": "Spanish",
}
_LANG_RE = re.compile(rf"\b({'|'.join(_LANGUAGES)})\b", re.I)

ProfileSource = Literal["llm", "heuristic"]


class CvExtractor(Protocol):
    async def extract(self, text: str) -> ExtractedCv: ...


class CvProfile(BaseModel):
    skills: list[str] = Field(default_factory=list)
    # Unknown is not zero: the web sends a years filter only for a known value. Profiles
    # stored before this have 0.0 for unknown as well.
    years_experience: float | None = Field(
        default=None,
        description="Years of work experience; null when neither the LLM nor the employment "
        "dates in the CV give any (unknown, not zero)",
    )
    languages: list[str] = Field(default_factory=list)
    language_levels: dict[str, str] = Field(default_factory=dict)
    city: str | None = None
    seniority: Seniority | None = None
    desired_roles: list[str] = Field(default_factory=list)
    # Profiles stored before LLM extraction have no source and were all heuristic.
    source: ProfileSource = "heuristic"


MIN_CV_YEAR = 1950


def _month(year: str, month: str, today: date) -> int | None:
    y, m = int(year), int(month)
    if not 1 <= m <= 12 or y < MIN_CV_YEAR:
        return None
    return min(y * 12 + m, today.year * 12 + today.month)


def _employment_ranges(text: str, today: date) -> list[tuple[int, int]]:
    now = today.year * 12 + today.month
    ranges = []
    for m in _RANGE_RE.finditer(text):
        start = _month(m["y1"], m["m1"], today)
        end = _month(m["y2"], m["m2"], today) if m["y2"] else now
        if start is not None and end is not None and end > start:
            ranges.append((start, end))
    for m in _YEAR_RANGE_RE.finditer(text):
        # Whole years from January of the first: "2016 – 2021" counts as five years.
        start = _month(m["y1"], "1", today)
        end = _month(m["y2"], "1", today) if m["y2"] else now
        if start is not None and end is not None and end > start:
            ranges.append((start, end))
    return sorted(ranges)


# A heading at the start of any line but the first, after whitespace other than newlines, so
# each line is tried once; `\n\s*` rescanned all blank lines after each newline (quadratic).
_EDUCATION_RE = re.compile(r"(?<=\n)[^\S\n]*(?:education|vzdělání)\b", re.I)
# A line that is only an experience heading: "Praxe v rámci studia" under education is not.
_EXPERIENCE_HEADING_RE = re.compile(
    r"(?<=\n)[^\S\n]*+(?:"
    r"(?:(?:work|professional)[^\S\n]+)?experience|"
    r"employment(?:[^\S\n]+history)?|work[^\S\n]+history|"
    r"pracovní[^\S\n]+(?:zkušenosti|praxe|historie)|praxe|zkušenosti|zaměstnání"
    r")[^\S\n]*+:?[^\S\n]*+(?=\n|\Z)",
    re.I,
)


def _without_education(text: str) -> str:
    """The text without its education sections: each runs from an Education heading to the
    next experience heading, or to the end when none follows."""
    kept: list[str] = []
    resume = 0
    for education in _EDUCATION_RE.finditer(text):
        if education.start() < resume:
            continue
        kept.append(text[resume : education.start()])
        experience = _EXPERIENCE_HEADING_RE.search(text, education.end())
        if experience is None:
            return "\n".join(kept)
        resume = experience.start()
    kept.append(text[resume:])
    return "\n".join(kept)


def _experience_years(text: str, today: date) -> float | None:
    """Months covered by employment ranges written as MM/YYYY – MM/YYYY|Present, MM.YYYY, or
    years only (YYYY – YYYY|dosud), overlapping jobs counted once; None without any range.
    Education sections are not read (`_without_education`)."""
    ranges = _employment_ranges(_without_education(text), today)
    if not ranges:
        return None
    months = 0
    covered_until = 0
    for start, end in ranges:
        months += max(0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return min(round(months / 12, 1), MAX_EXPERIENCE_YEARS)


async def heuristic_profile(text: str, today: date | None = None) -> CvProfile:
    """Regexes over up to 50,000 characters, so they run in a thread."""
    return await asyncio.to_thread(_heuristic_profile, text, today or date.today())


def _heuristic_profile(text: str, today: date) -> CvProfile:
    # The heuristic extractor is async only to fit the extractor interface; it never awaits.
    facts = asyncio.run(HeuristicExtractor().extract("", None, text))
    return CvProfile(
        skills=facts.tech_stack,
        years_experience=_experience_years(text, today),
        languages=sorted({_LANGUAGES[m.group(1).lower()] for m in _LANG_RE.finditer(text)}),
        city=facts.office_city,
    )


def _bounded_years(years: float | None) -> float | None:
    return None if years is None else min(max(years, 0.0), MAX_EXPERIENCE_YEARS)


def _clean_list(items: list[str], limit: int) -> list[str]:
    cleaned = (clean_text(item)[:MAX_ITEM_CHARS] for item in items)
    return list(dict.fromkeys(item for item in cleaned if item))[:limit]


def sanitized(profile: CvProfile) -> CvProfile:
    """The profile as it may go into a prompt: no role markers, bounded strings and lists,
    also for profiles stored before extraction cleaned its output."""
    levels = {
        name: level
        for raw, raw_level in list(profile.language_levels.items())[:MAX_SKILLS]
        if (name := clean_text(raw)[:MAX_ITEM_CHARS])
        and (level := clean_text(raw_level)[:MAX_ITEM_CHARS])
    }
    city = clean_text(profile.city)[:MAX_ITEM_CHARS] if profile.city else None
    return profile.model_copy(
        update={
            "skills": _clean_list(profile.skills, MAX_SKILLS),
            "years_experience": _bounded_years(profile.years_experience),
            "languages": _clean_list(profile.languages, MAX_SKILLS),
            "language_levels": levels,
            "city": city or None,
            "desired_roles": _clean_list(profile.desired_roles, 3),
        }
    )


# The contract of `ProfileEdits`, which the web client mirrors; skills are bounded like a CV
# profile's.
MAX_EDITED_SKILLS = MAX_SKILLS
MAX_MUST_HAVE = 20
MAX_DEAL_BREAKERS = 20
EDITED_ITEM_CHARS = MAX_ITEM_CHARS

EditedItem = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=EDITED_ITEM_CHARS)
]


class ProfileEdits(BaseModel):
    """What the user set in their profile by hand, sent with a chat question. Typed by the
    user, so it is data for the agent like the CV profile, never part of its instructions."""

    skills: list[EditedItem] = Field(
        default_factory=list,
        max_length=MAX_EDITED_SKILLS,
        description="The skills, tools, licences and certificates the user says they have, "
        "read from the CV at first and edited since",
    )
    must_have: list[EditedItem] = Field(
        default_factory=list,
        max_length=MAX_MUST_HAVE,
        description="What a job should ask for or offer",
    )
    deal_breakers: list[EditedItem] = Field(
        default_factory=list,
        max_length=MAX_DEAL_BREAKERS,
        description="What the user does not want in a job",
    )


def edits_summary(edits: ProfileEdits, cv: CvProfile | None) -> str:
    """The edits as the agent reads them, a JSON object of the lists that are not empty, or
    empty. Skills that are the CV's own, in any order or case, are left out: the user changed
    nothing, and the CV profile (`cv`, sanitised) lists them already."""
    fields = {
        "skills": _clean_list(edits.skills, MAX_EDITED_SKILLS),
        "must_have": _clean_list(edits.must_have, MAX_MUST_HAVE),
        "deal_breakers": _clean_list(edits.deal_breakers, MAX_DEAL_BREAKERS),
    }
    if cv is not None and _folded(fields["skills"]) == _folded(cv.skills):
        fields["skills"] = []
    kept = {name: items for name, items in fields.items() if items}
    return json.dumps(kept, ensure_ascii=False) if kept else ""


def _folded(items: list[str]) -> set[str]:
    return {item.casefold() for item in items}


def merge_profiles(llm: ExtractedCv, heuristic: CvProfile) -> CvProfile:
    """The LLM fields win; the heuristic fills what the LLM left empty, and its skills are
    added because its keyword list is precise even where it misses most of a CV."""
    levels = {lang.name.strip().capitalize(): lang.level for lang in llm.langs}
    return CvProfile(
        skills=list(dict.fromkeys([*llm.skills, *heuristic.skills])),
        years_experience=heuristic.years_experience if llm.years is None else llm.years,
        languages=sorted({*levels, *heuristic.languages}),
        language_levels={name: level for name, level in levels.items() if level},
        city=llm.city or heuristic.city,
        seniority=llm.sen,
        desired_roles=llm.roles,
        source="llm",
    )


async def build_profile(
    text: str, today: date | None = None, extractor: CvExtractor | None = None
) -> CvProfile:
    heuristic = await heuristic_profile(text, today)
    if extractor is None:
        return heuristic
    try:
        extracted = await extractor.extract(text)
    except (LLMError, ExtractionError, BudgetExceeded, ValueError) as exc:
        log.warning(
            "cv_extraction_fallback error=%s",
            type(exc).__name__,
            extra={"event": "cv_extraction_fallback", "error": type(exc).__name__},
        )
        return heuristic
    return merge_profiles(extracted, heuristic)


class Comparison(BaseModel):
    matched_skills: list[str]
    missing_required: list[str]
    missing_nice_to_have: list[str]
    years_required: int | None
    # None when the job asks for years and the CV's are unknown.
    years_gap: float | None
    location_fit: str


def _mentions(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I))


# Extracted skills are free-form ("async programming", "rest apis", "testing"), CVs name the
# tools ("asyncio", "FastAPI", "pytest"). Matching word stems bridges most of that gap.
_STOPWORDS = {
    "and",
    "or",
    "of",
    "the",
    "with",
    "in",
    "for",
    "experience",
    "knowledge",
    "skills",
    "development",
    "programming",
    "design",
    "systems",
    "system",
    "basic",
    "advanced",
    "valid",
    # Czech postings
    "pro",
    "nebo",
    "jako",
    "další",
    "zkušenost",
    "zkušenosti",
    "znalost",
    "znalosti",
    "práce",
    "vývoj",
    "služby",
    "platný",
    "platné",
    "základní",
    "pokročilá",
    "praxe",
}
_ALIASES = {
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "rest": "api",
    "apis": "api",
    "unit": "test",
    "testing": "test",
    "ci/cd": "ci",
    "message": "rabbitmq",
    "queues": "rabbitmq",
    "queue": "rabbitmq",
    "database": "sql",
    "databases": "sql",
    "databáze": "sql",
    "relational": "sql",
    "relační": "sql",
}


# Extraction sometimes returns soft skills and personal traits despite the prompt; a CV cannot
# "lack" these, and nobody can show a clean criminal record or physical fitness in one.
_SOFT_SKILLS = {
    "accountability",
    "communication",
    "problem solving",
    "problem-solving",
    "teamwork",
    "team player",
    "ownership",
    "proactivity",
    "curiosity",
    "english",
    "software development",
    "reliability",
    "flexibility",
    "punctuality",
    "empathy",
    "patience",
    "customer orientation",
    "stress resistance",
    "physical fitness",
    "clean criminal record",
    "willingness to learn",
    "komunikace",
    "samostatnost",
    "týmová spolupráce",
    "angličtina",
    "spolehlivost",
    "pečlivost",
    "flexibilita",
    "dochvilnost",
    "empatie",
    "trpělivost",
    "komunikativnost",
    "zákaznický přístup",
    "odolnost vůči stresu",
    "fyzická zdatnost",
    "trestní bezúhonnost",
    "bezúhonnost",
    "ochota učit se",
    "manuální zručnost",
}


STEM = 4


def _skill_words(skill: str) -> list[tuple[str, bool]]:
    """The requirement's meaningful words, each with whether it must be a whole word of the CV:
    those shorter than a stem ("go", "sql") would match inside any word ("good", "mysql"). An
    alias names what CVs write instead ("database" -> "sql" in "PostgreSQL"), so it need not."""
    words = re.findall(r"[\w+#/]+", skill.lower())
    return [
        (_ALIASES[w], False) if w in _ALIASES else (w, len(w) < STEM)
        for w in words
        if len(w) >= 2 and w not in _STOPWORDS
    ]


def _covers(cv_haystack: str, cv_skills: set[str], skill: str) -> bool:
    """True when the CV mentions the skill. A requirement naming vocabulary skills is covered
    when the CV has each of them in any language or spelling ("řidičský průkaz sk. C" vs. "C
    licence"), and only then: "driving licence c" shares every word but the category with "B".
    Otherwise the CV must have at least half of the meaningful words, by 4-letter stem ("async"
    matches "asyncio", "test" matches "pytest") or whole when shorter. Half rather than all,
    because postings pad tools with descriptions: "docker a kontejnerizace"."""
    if _mentions(cv_haystack, skill):
        return True
    named = set(find_skills(skill))
    if named:
        return named <= cv_skills
    words = _skill_words(skill)
    hits = sum(_has_word(cv_haystack, word, whole) for word, whole in words)
    return bool(words) and hits * 2 >= len(words)


def _has_word(cv_haystack: str, word: str, whole: bool) -> bool:
    return _mentions(cv_haystack, word) if whole else word[:STEM] in cv_haystack


def compare(
    profile: CvProfile,
    job_stack: list[str],
    requirements_text: str,
    nice_to_have_text: str,
    years_required: int | None,
    remote_policy: str | None,
    office_city: str | None,
    required_skills: list[str] | None = None,
    nice_to_have_skills: list[str] | None = None,
    cv_text: str = "",
) -> Comparison:
    """Skills are any job skill, tool, licence or qualification. Uses the skills extracted per
    section at ingest when available; otherwise attributes the job's skill list (tech_stack)
    to sections by searching the section texts. A skill counts as covered
    when it is in the CV profile or mentioned anywhere in the CV text.
    """

    haystack = " ".join([cv_text.lower(), *profile.skills])
    cv_skills = set(find_skills(cv_text)) | set(profile.skills)

    def covered(skill: str) -> bool:
        return skill.lower() in profile.skills or _covers(haystack, cv_skills, skill)

    if required_skills or nice_to_have_skills:
        required = {s.lower() for s in required_skills or []} - _SOFT_SKILLS
        nice = {s.lower() for s in nice_to_have_skills or []} - required - _SOFT_SKILLS
    else:
        required = {t for t in job_stack if _mentions(requirements_text, t)}
        nice = {t for t in job_stack if t not in required and _mentions(nice_to_have_text, t)}
        # Stack items not attributable to a section count as required: safer to over-report.
        required |= set(job_stack) - required - nice

    if remote_policy and remote_policy.startswith("remote"):
        location_fit = "remote"
    elif office_city and profile.city and in_city(office_city, profile.city):
        location_fit = "same_city"
    elif office_city:
        location_fit = "relocation_or_commute"
    else:
        location_fit = "unknown"

    return Comparison(
        matched_skills=sorted(s for s in required | nice if covered(s)),
        missing_required=sorted(s for s in required if not covered(s)),
        missing_nice_to_have=sorted(s for s in nice if not covered(s)),
        years_required=years_required,
        years_gap=_years_gap(years_required, profile.years_experience),
        location_fit=location_fit,
    )


def _years_gap(years_required: int | None, years: float | None) -> float | None:
    if not years_required:
        return 0.0
    if years is None:
        return None
    return round(max(0.0, years_required - years), 1)
