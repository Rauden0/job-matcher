import argparse
import asyncio
import json
import re
import statistics
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from eval_llm import eval_llm
from extraction_metrics import field_matches, normalize_city, normalize_tech

from jobmatcher.config import get_settings
from jobmatcher.domain import JobFacts
from jobmatcher.errors import ExtractionError, LLMError
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.extraction import Extractor, LLMExtractor
from jobmatcher.llm import LLMClient, get_llm
from jobmatcher.observability import Stopwatch, UsageMeter

HERE = Path(__file__).parent
RESULTS = HERE / "extraction" / "results"
FIELDS = (
    "seniority",
    "years",
    "remote",
    "city",
    "contract",
    "salary_min",
    "salary_max",
    "currency",
)
CZECH_CHARS = re.compile(r"[ěščřžýůťďň]", re.I)


@dataclass(frozen=True)
class Case:
    id: str
    source: str
    lang: str
    domain: str
    title: str
    location: str | None
    text: str
    gold: dict[str, Any]


@dataclass
class CaseResult:
    id: str
    source: str
    lang: str
    domain: str
    ok: bool
    attempts: int
    latency_s: float
    input_tokens: int
    output_tokens: int
    fields: dict[str, bool] = field(default_factory=dict)
    skills_hit: int = 0
    skills_gold: int = 0
    skills_precise: int = 0
    skills_pred: int = 0
    predicted: dict[str, Any] = field(default_factory=dict)


def load_golden() -> list[Case]:
    postings = {
        p["id"]: p
        for p in yaml.safe_load((HERE / "fixtures" / "postings.yaml").read_text(encoding="utf-8"))
    }
    cases = []
    for label in yaml.safe_load((HERE / "extraction_golden.yaml").read_text(encoding="utf-8")):
        posting = postings[label["id"]]
        text = posting["description"]
        gold = {
            "seniority": label["seniority"],
            "years": label["years_required_min"],
            "remote": label["remote_policy"],
            "city": label["office_city"],
            "contract": label["contract_type"],
            "salary_min": None,
            "salary_max": None,
            "currency": None,
            "skills": label["tech"],
        }
        lang = "cs" if CZECH_CHARS.search(text) else "en"
        title, location = posting["title"], posting["location"]
        cases.append(Case(label["id"], "golden", lang, "-", title, location, text, gold))
    return cases


def load_labelled() -> list[Case]:
    raw = yaml.safe_load((HERE / "extraction" / "postings.yaml").read_text(encoding="utf-8"))
    return [
        Case(
            c["id"],
            "labelled",
            c["lang"],
            "it" if c["domain"] == "it" else "non-it",
            c["title"],
            c["location"],
            c["text"],
            c["gold"],
        )
        for c in raw
    ]


def load_cases(which: str) -> list[Case]:
    loaders = {"golden": [load_golden], "labelled": [load_labelled]}
    chosen = loaders.get(which, [load_golden, load_labelled])
    return [case for load in chosen for case in load()]


def predicted_fields(facts: JobFacts) -> dict[str, Any]:
    return {
        "seniority": facts.seniority,
        "years": facts.years_required_min,
        "remote": facts.remote_policy,
        "city": facts.office_city,
        "contract": facts.contract_type,
        "salary_min": facts.salary_min,
        "salary_max": facts.salary_max,
        "currency": facts.currency,
        "skills": sorted({*facts.tech_stack, *facts.required_skills, *facts.nice_to_have_skills}),
    }


def city_key(value: object) -> object:
    city = normalize_city(value)
    if not isinstance(city, str):
        return city
    first = re.split(r"\s[-–]\s|-|\(", city)[0]
    return re.sub(r"\s*\d+$", "", first).strip()


def field_ok(name: str, predicted: object, gold: object) -> bool:
    if name == "city":
        accepted = gold if isinstance(gold, list) else [gold]
        return field_matches([city_key(g) for g in accepted], city_key(predicted))
    if name == "currency" and isinstance(predicted, str):
        predicted = predicted.upper()
    return field_matches(gold, predicted)


def same_skill(a: str, b: str) -> bool:
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    return len(short) >= 3 and short in long


def norm(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text.casefold()).strip()


def skill_match(gold: str | list[str], predicted: str) -> bool:
    synonyms = normalize_tech(gold if isinstance(gold, list) else [gold])
    names = normalize_tech([predicted])
    return any(same_skill(norm(s), norm(p)) for s in synonyms for p in names)


def skill_hits(gold_items: list[str | list[str]], predicted: set[str]) -> tuple[int, int]:
    gold_sets = [normalize_tech(g if isinstance(g, list) else [g]) for g in gold_items]
    hit = sum(any(same_skill(s, p) for s in synonyms for p in predicted) for synonyms in gold_sets)
    precise = sum(any(same_skill(s, p) for g in gold_sets for s in g) for p in predicted)
    return hit, precise


def score(case: Case, predicted: dict[str, Any], result: CaseResult) -> None:
    result.predicted = predicted
    result.fields = {
        name: field_ok(name, predicted[name], case.gold[name])
        for name in FIELDS
        if name in case.gold
    }
    predicted_skills = normalize_tech(predicted["skills"])
    result.skills_hit, result.skills_precise = skill_hits(case.gold["skills"], predicted_skills)
    result.skills_gold, result.skills_pred = len(case.gold["skills"]), len(predicted_skills)


async def run_case(extractor: Extractor, meter: UsageMeter, case: Case) -> CaseResult:
    meter.calls.clear()
    watch = Stopwatch()
    facts: JobFacts | None
    try:
        facts = await extractor.extract(case.title, case.location, case.text)
    except (ExtractionError, LLMError):
        facts = None
    result = CaseResult(
        id=case.id,
        source=case.source,
        lang=case.lang,
        domain=case.domain,
        ok=facts is not None,
        attempts=len(meter.calls),
        latency_s=watch.elapsed_s,
        input_tokens=meter.input_tokens,
        output_tokens=meter.output_tokens,
    )
    score(case, predicted_fields(facts or JobFacts()), result)
    return result


def rescore(path: Path, cases: list[Case]) -> list[CaseResult]:
    """Scores a saved run again, e.g. after a gold label was corrected, without calling the
    model. Cases the run does not contain are left out."""
    by_id = {case.id: case for case in cases}
    results = []
    for saved in json.loads(path.read_text(encoding="utf-8")):
        case = by_id.get(saved["id"])
        if case is None:
            continue
        result = CaseResult(**{**saved, "fields": {}, "predicted": {}})
        score(case, saved["predicted"], result)
        results.append(result)
    return results


def pct(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.0f}%" if values else "-"


def quantile(values: list[float], q: float) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=100, method="inclusive")[int(q * 100) - 1]


def skills_prf(results: list[CaseResult]) -> tuple[float, float, float]:
    gold = sum(r.skills_gold for r in results)
    pred = sum(r.skills_pred for r in results)
    recall = sum(r.skills_hit for r in results) / gold if gold else 0.0
    precision = sum(r.skills_precise for r in results) / pred if pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def field_accuracy(results: list[CaseResult]) -> float:
    return statistics.mean(sum(r.fields.values()) / len(r.fields) for r in results)


def overall(results: list[CaseResult]) -> float:
    """Mean of the per-field accuracies and the skills F1; the CI gate."""
    per_field = [
        statistics.mean(r.fields[name] for r in results if name in r.fields)
        for name in FIELDS
        if any(name in r.fields for r in results)
    ]
    return statistics.mean([*per_field, skills_prf(results)[2]])


def subsets(results: list[CaseResult]) -> dict[str, list[CaseResult]]:
    groups = {"all": results}
    for key in ("golden", "labelled"):
        groups[key] = [r for r in results if r.source == key]
    for key in ("it", "non-it"):
        groups[key] = [r for r in results if r.domain == key]
    for key in ("cs", "en"):
        groups[key] = [r for r in results if r.lang == key]
    return {name: group for name, group in groups.items() if group}


def report(label: str, results: list[CaseResult], is_llm: bool) -> str:
    lines = [f"### {label}", ""]
    lines.append("| subset | n | " + " | ".join(FIELDS) + " | all fields | skills P / R / F1 |")
    lines.append("|---" * (len(FIELDS) + 4) + "|")
    for name, subset in subsets(results).items():
        accuracy = [pct([r.fields[f] for r in subset if f in r.fields]) for f in FIELDS]
        exact = pct([all(r.fields.values()) for r in subset])
        p, r_, f1 = skills_prf(subset)
        lines.append(
            f"| {name} | {len(subset)} | "
            + " | ".join(accuracy)
            + f" | {exact} | {p:.2f} / {r_:.2f} / {f1:.2f} |"
        )
    invented = sum(r.source == "golden" and r.predicted["salary_min"] is not None for r in results)
    lines += [
        "",
        f"Mean field accuracy: **{100 * field_accuracy(results):.1f}%** - "
        f"overall (fields + skills F1): **{overall(results):.2f}** - "
        f"invented salaries (golden): {invented}",
    ]
    if is_llm:
        latencies = [r.latency_s for r in results]
        first_try = [r.ok and r.attempts == 1 for r in results]
        lines += [
            "",
            "| valid JSON 1st try | valid after retry | latency p50 | latency p95 "
            "| tokens in (avg) | tokens out (avg) |",
            "|---|---|---|---|---|---|",
            f"| {pct(first_try)} | {pct([r.ok for r in results])} "
            f"| {quantile(latencies, 0.5):.1f}s | {quantile(latencies, 0.95):.1f}s "
            f"| {statistics.mean(r.input_tokens for r in results):.0f} "
            f"| {statistics.mean(r.output_tokens for r in results):.0f} |",
        ]
    return "\n".join(lines)


def mismatches(cases: list[Case], results: list[CaseResult]) -> list[str]:
    lines = []
    for case, result in zip(cases, results, strict=True):
        if not result.ok:
            lines.append(f"- {case.id}: no valid output")
            continue
        lines += [
            f"- {case.id}.{name}: expected {case.gold[name]!r}, got {result.predicted[name]!r}"
            for name, ok in result.fields.items()
            if not ok
        ]
    return lines


def build_llm(args: argparse.Namespace, meter: UsageMeter) -> tuple[str, LLMClient]:
    if args.chat_model or args.model:
        return eval_llm(args, meter=meter, structured_output=not args.no_structured_output)
    llm = get_llm(meter=meter)
    if llm is None:
        sys.exit("no LLM configured; set LLM_PROVIDER/LLM_MODEL or pass --heuristic")
    return get_settings().llm_model, llm


def build_extractor(args: argparse.Namespace, meter: UsageMeter) -> tuple[str, Extractor, bool]:
    if args.heuristic:
        return "heuristic", HeuristicExtractor(), False
    model, llm = build_llm(args, meter)
    label = model + (" (schema in prompt only)" if args.no_structured_output else "")
    if not args.prompt:
        return args.label or label, LLMExtractor(llm), True
    system = Path(args.prompt).read_text(encoding="utf-8").strip()
    return args.label or f"{label} + {Path(args.prompt).stem}", LLMExtractor(llm, system), True


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("all", "golden", "labelled"), default="all")
    parser.add_argument("--heuristic", action="store_true", help="use the regex baseline")
    parser.add_argument("--model", help="an OpenAI-compatible model instead of the .env one")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--chat-model", action="store_true", help="use CHAT_LLM_* from .env")
    parser.add_argument("--no-structured-output", action="store_true")
    parser.add_argument("--reasoning-effort", default="", choices=["", "low", "medium", "high"])
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--prompt", help="file with a system prompt to try instead of the default")
    parser.add_argument("--label")
    parser.add_argument("--limit", type=int)
    parser.add_argument("-v", "--verbose", action="store_true", help="list every mismatch")
    parser.add_argument("--fail-under", type=float, help="exit 1 when overall is lower")
    parser.add_argument("--pace", type=float, default=0, help="seconds between cases (rate limits)")
    parser.add_argument(
        "--rescore", nargs="+", metavar="RUN", help="re-score saved runs against the current gold"
    )
    args = parser.parse_args()

    cases = load_cases(args.set)[: args.limit]
    if args.rescore:
        for path in args.rescore:
            results = rescore(Path(path), cases)
            is_llm = any(r.attempts for r in results)
            print(report(Path(path).stem, results, is_llm), end="\n\n")
        return
    meter = UsageMeter()
    label, extractor, is_llm = build_extractor(args, meter)
    if is_llm:
        await run_case(extractor, meter, cases[0])  # warm-up: loads the model into memory
    results = []
    for case in cases:
        results.append(await run_case(extractor, meter, case))
        await asyncio.sleep(args.pace)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{re.sub(r'[^\w.-]+', '_', label)}.json"
    out.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(report(label, results, is_llm))
    if args.verbose:
        print("\n" + "\n".join(mismatches(cases, results)))
    final = overall(results)
    if args.fail_under is not None and final < args.fail_under:
        sys.exit(f"overall {final:.2f} is below --fail-under {args.fail_under:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
