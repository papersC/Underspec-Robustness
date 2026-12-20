"""Math500 dataset loader and weakness-controlled query construction (Algorithm 1)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .config import WEAKNESS_BANDS, WeaknessBand
from .prompts import render_prompt


@dataclass
class Criterion:
    criterion_id: str
    description: str


@dataclass
class MathProblem:
    problem_id: str
    question: str
    gold_answer: str
    category: str = "Unknown"
    level: Optional[int] = None


@dataclass
class WeakQueryRecord:
    problem_id: str
    question: str
    gold_answer: str
    category: str
    band: str
    weak_query: str
    criteria: List[Criterion]
    omitted_criterion_ids: List[str]
    weakness_score: float
    accepted: bool
    attempts: int
    failure_reasons: List[str] = field(default_factory=list)

    @property
    def total_criteria(self) -> int:
        return len(self.criteria)

    @property
    def omitted_count(self) -> int:
        return len(self.omitted_criterion_ids)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_criteria"] = self.total_criteria
        d["omitted_count"] = self.omitted_count
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WeakQueryRecord":
        criteria = [
            Criterion(**c) if isinstance(c, dict) else c
            for c in data.get("criteria", [])
        ]
        return cls(
            problem_id=str(data["problem_id"]),
            question=str(data["question"]),
            gold_answer=str(data["gold_answer"]),
            category=str(data.get("category", "Unknown")),
            band=str(data["band"]),
            weak_query=str(data["weak_query"]),
            criteria=criteria,
            omitted_criterion_ids=list(data.get("omitted_criterion_ids", [])),
            weakness_score=float(data["weakness_score"]),
            accepted=bool(data.get("accepted", True)),
            attempts=int(data.get("attempts", 1)),
            failure_reasons=list(data.get("failure_reasons", [])),
        )


def compute_weakness_score(omitted_count: int, total_criteria: int) -> float:
    """Compute W_m(w_i) = m_i / T_i."""
    if total_criteria <= 0:
        raise ValueError("total_criteria must be positive.")
    if omitted_count < 0 or omitted_count > total_criteria:
        raise ValueError(
            f"omitted_count ({omitted_count}) must be in [0, {total_criteria}]."
        )
    return omitted_count / total_criteria


def classify_weakness_band(score: float) -> Optional[str]:
    """Return 'low', 'moderate', 'high', or None if outside [0.20, 0.80)."""
    for name, band in WEAKNESS_BANDS.items():
        if band.contains(score):
            return name
    return None


def feasible_omission_counts(total_criteria: int, band: WeaknessBand) -> List[int]:
    """Return integer omission counts m in [1, T-1] such that m/T falls in band."""
    if total_criteria <= 1:
        return []
    return [m for m in range(1, total_criteria) if band.contains(m / total_criteria)]


def load_math500_jsonl(path: Path) -> List[MathProblem]:
    """Load Math500 problems from a local JSONL file."""
    problems: List[MathProblem] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            problems.append(
                MathProblem(
                    problem_id=str(
                        row.get("problem_id")
                        or row.get("unique_id")
                        or row.get("id")
                        or f"math500_{idx:04d}"
                    ),
                    question=str(row.get("question") or row["problem"]),
                    gold_answer=str(row.get("gold_answer") or row["answer"]),
                    category=str(row.get("category") or row.get("subject", "Unknown")),
                    level=row.get("level"),
                )
            )
    return problems


def load_math500_hf(
    dataset_name: str = "HuggingFaceH4/MATH-500",
    split: str = "test",
) -> List[MathProblem]:
    """Load Math500 problems from Hugging Face datasets."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading from Hugging Face requires the 'datasets' package. "
            "Install it with: pip install datasets"
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    problems: List[MathProblem] = []
    for idx, row in enumerate(ds):
        problems.append(
            MathProblem(
                problem_id=str(row.get("unique_id") or f"math500_{idx:04d}"),
                question=str(row["problem"]),
                gold_answer=str(row["answer"]),
                category=str(row.get("subject", "Unknown")),
                level=row.get("level"),
            )
        )
    return problems


def load_weak_queries_jsonl(path: Path) -> List[WeakQueryRecord]:
    """Load constructed weak queries from a JSONL file."""
    records: List[WeakQueryRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(WeakQueryRecord.from_dict(json.loads(line)))
    return records


def save_weak_queries_jsonl(records: Iterable[WeakQueryRecord], path: Path) -> None:
    """Write constructed weak queries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def build_matched_subset(
    records: Sequence[WeakQueryRecord],
    required_bands: Sequence[str] = ("low", "moderate", "high"),
) -> List[WeakQueryRecord]:
    """Retain only source problems with accepted weak queries in all required bands."""
    by_problem: Dict[str, Dict[str, WeakQueryRecord]] = {}
    for rec in records:
        if not rec.accepted:
            continue
        by_problem.setdefault(rec.problem_id, {})[rec.band] = rec

    matched: List[WeakQueryRecord] = []
    for pid in sorted(by_problem.keys()):
        band_map = by_problem[pid]
        if all(b in band_map for b in required_bands):
            for b in required_bands:
                matched.append(band_map[b])
    return matched


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from an LLM reply, stripping optional markdown fences."""
    fence = chr(96) * 3
    cleaned = text.strip()
    if cleaned.startswith(fence):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith(fence):
            lines = lines[1:]
        if lines and lines[-1].strip() == fence:
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model output: {text[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def extract_criteria(
    problem: MathProblem,
    client: Any,
    model: str,
    max_tokens: int = 2048,
    prompts_dir: Path | None = None,
) -> List[Criterion]:
    """Extract atomic query-specification criteria R_i for a source problem."""
    prompt = render_prompt(
        "rubric_extraction",
        {
            "ORIGINAL_QUESTION": problem.question,
            "GOLD_ANSWER": problem.gold_answer,
        },
        prompts_dir=prompts_dir,
    )
    resp = client.chat_completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    parsed = extract_json_object(resp.text)
    raw_criteria = parsed.get("query_specification_criteria", [])
    return [
        Criterion(
            criterion_id=str(item["criterion_id"]),
            description=str(item["description"]),
        )
        for item in raw_criteria
    ]


def construct_weak_query(
    problem: MathProblem,
    criteria: Sequence[Criterion],
    target_band_name: str,
    client: Any,
    model: str,
    omission_detector: Callable[[str, Sequence[Criterion]], List[str]],
    max_attempts: int = 5,
    max_tokens: int = 2048,
    prompts_dir: Path | None = None,
) -> WeakQueryRecord:
    """Algorithm 1: Band-specific weak-query generation with validation & revision."""
    if target_band_name not in WEAKNESS_BANDS:
        raise ValueError(f"Unknown weakness band: {target_band_name}")
    band = WEAKNESS_BANDS[target_band_name]
    feasible = feasible_omission_counts(len(criteria), band)
    if not feasible:
        return WeakQueryRecord(
            problem_id=problem.problem_id,
            question=problem.question,
            gold_answer=problem.gold_answer,
            category=problem.category,
            band=target_band_name,
            weak_query="",
            criteria=list(criteria),
            omitted_criterion_ids=[],
            weakness_score=0.0,
            accepted=False,
            attempts=0,
            failure_reasons=["band_unattainable"],
        )

    target_mid = feasible[len(feasible) // 2]
    current_query = ""
    last_omitted: List[str] = []
    last_score = 0.0
    last_reasons: List[str] = []

    for attempt in range(1, max_attempts + 1):
        if attempt == 1:
            gen_prompt = render_prompt(
                "weak_query_generation",
                {"ORIGINAL_QUESTION": problem.question},
                prompts_dir=prompts_dir,
            )
            gen_resp = client.chat_completion(
                model=model,
                messages=[{"role": "user", "content": gen_prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            current_query = gen_resp.text.strip()
        else:
            omitted_set = set(last_omitted)
            present = [c for c in criteria if c.criterion_id not in omitted_set]
            omitted = [c for c in criteria if c.criterion_id in omitted_set]
            add_back: List[str] = []
            remove_more: List[str] = []
            if len(omitted) > target_mid:
                k = len(omitted) - target_mid
                add_back = [f"{c.criterion_id}: {c.description}" for c in omitted[:k]]
            elif len(omitted) < target_mid:
                k = target_mid - len(omitted)
                remove_more = [f"{c.criterion_id}: {c.description}" for c in present[:k]]

            rev_prompt = render_prompt(
                "weak_query_revision",
                {
                    "ORIGINAL_QUESTION": problem.question,
                    "CURRENT_WEAK_QUERY": current_query,
                    "TARGET_BAND": f"{band.name} ([{band.lower:.2f}, {band.upper:.2f}))",
                    "FAILURE_REASONS": "; ".join(last_reasons),
                    "CRITERIA_TO_ADD": "; ".join(add_back) if add_back else "None",
                    "CRITERIA_TO_REMOVE": "; ".join(remove_more) if remove_more else "None",
                },
                prompts_dir=prompts_dir,
            )
            rev_resp = client.chat_completion(
                model=model,
                messages=[{"role": "user", "content": rev_prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            current_query = rev_resp.text.strip()

        omitted_ids = omission_detector(current_query, criteria)
        score = compute_weakness_score(len(omitted_ids), len(criteria))

        qc_prompt = render_prompt(
            "weak_query_quality_check",
            {
                "ORIGINAL_QUESTION": problem.question,
                "WEAK_QUERY": current_query,
            },
            prompts_dir=prompts_dir,
        )
        qc_resp = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": qc_prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        qc = extract_json_object(qc_resp.text)

        reasons: List[str] = []
        if not bool(qc.get("task_relevance", False)):
            reasons.append("not_task_relevant")
        if not bool(qc.get("recoverable", False)):
            reasons.append("not_recoverable")
        if bool(qc.get("hallucinated_additions", True)):
            reasons.append("hallucinated_additions")
        if not band.contains(score):
            direction = "too_specific" if score < band.lower else "too_weak"
            reasons.append(f"out_of_band:{direction}({score:.3f})")

        last_omitted = omitted_ids
        last_score = score
        last_reasons = reasons

        if not reasons:
            return WeakQueryRecord(
                problem_id=problem.problem_id,
                question=problem.question,
                gold_answer=problem.gold_answer,
                category=problem.category,
                band=target_band_name,
                weak_query=current_query,
                criteria=list(criteria),
                omitted_criterion_ids=omitted_ids,
                weakness_score=score,
                accepted=True,
                attempts=attempt,
                failure_reasons=[],
            )

    return WeakQueryRecord(
        problem_id=problem.problem_id,
        question=problem.question,
        gold_answer=problem.gold_answer,
        category=problem.category,
        band=target_band_name,
        weak_query=current_query,
        criteria=list(criteria),
        omitted_criterion_ids=last_omitted,
        weakness_score=last_score,
        accepted=False,
        attempts=max_attempts,
        failure_reasons=last_reasons,
    )
