"""Unit tests for Math500 loader, weakness scores, and Algorithm 1 construction."""

import json
from pathlib import Path
from typing import Dict, List

from underspec_robustness.client import LLMResponse
from underspec_robustness.config import WEAKNESS_BANDS
from underspec_robustness.dataset import (
    Criterion,
    MathProblem,
    WeakQueryRecord,
    build_matched_subset,
    classify_weakness_band,
    compute_weakness_score,
    construct_weak_query,
    feasible_omission_counts,
    load_math500_jsonl,
    load_weak_queries_jsonl,
    save_weak_queries_jsonl,
)


class _ScriptedConstructionClient:
    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat_completion(
        self, *, model: str, messages: List[Dict[str, str]], max_tokens: int, temperature: float = 0.0
    ) -> LLMResponse:
        text = self._responses[self.calls]
        self.calls += 1
        return LLMResponse(text=text, finish_reason="stop", input_tokens=50, output_tokens=30, model=model)


def test_weakness_score_and_feasibility():
    assert compute_weakness_score(2, 5) == 0.4
    assert classify_weakness_band(0.25) == "low"
    assert classify_weakness_band(0.50) == "moderate"
    assert classify_weakness_band(0.75) == "high"
    assert classify_weakness_band(0.10) is None
    assert classify_weakness_band(0.80) is None

    # For T=5: m=1 -> 0.20 (low), m=2 -> 0.40 (moderate), m=3 -> 0.60 (high)
    assert feasible_omission_counts(5, WEAKNESS_BANDS["low"]) == [1]
    assert feasible_omission_counts(5, WEAKNESS_BANDS["moderate"]) == [2]
    assert feasible_omission_counts(5, WEAKNESS_BANDS["high"]) == [3]
    # For T=2: only m=1 -> 0.50 (moderate); low and high are unattainable
    assert feasible_omission_counts(2, WEAKNESS_BANDS["low"]) == []
    assert feasible_omission_counts(2, WEAKNESS_BANDS["high"]) == []


def test_algorithm1_revision_and_acceptance():
    prob = MathProblem(
        problem_id="p1",
        question="Find the positive integer x such that x^2 - 5x + 6 = 0 and x is odd.",
        gold_answer="3",
        category="Algebra",
    )
    criteria = [Criterion(f"C{i}", f"Criterion {i}") for i in range(1, 6)]

    # Attempt 1: too specific (0 omitted), quality check passes -> triggers revision
    # Attempt 2: revised query omits 2 of 5 (0.40 -> moderate) -> accepted
    client = _ScriptedConstructionClient(
        [
            "Find the positive odd integer x solving x^2 - 5x + 6 = 0.",
            json.dumps({"task_relevance": True, "recoverable": True, "hallucinated_additions": False}),
            "Find an integer x solving the quadratic equation.",
            json.dumps({"task_relevance": True, "recoverable": True, "hallucinated_additions": False}),
        ]
    )

    def detector(query: str, crits):
        if "quadratic equation" in query:
            return ["C1", "C2"]  # 2/5 = 0.40 (moderate)
        return []  # 0/5 = 0.0 (too specific)

    rec = construct_weak_query(
        prob,
        criteria=criteria,
        target_band_name="moderate",
        client=client,
        model="llama-3.3-70b-versatile",
        omission_detector=detector,
        max_attempts=5,
    )
    assert rec.accepted is True
    assert rec.attempts == 2
    assert rec.weakness_score == 0.4
    assert rec.omitted_count == 2


def test_jsonl_roundtrip_and_matched_subset(tmp_path: Path):
    src_path = tmp_path / "math500.jsonl"
    src_path.write_text(
        json.dumps({"unique_id": "p1", "problem": "2+2?", "answer": "4", "subject": "Prealgebra"}) + "\n",
        encoding="utf-8",
    )
    probs = load_math500_jsonl(src_path)
    assert len(probs) == 1 and probs[0].problem_id == "p1"

    crits = [Criterion("C1", "operand"), Criterion("C2", "operator")]
    recs = [
        WeakQueryRecord("p1", "q1", "4", "Algebra", b, f"wq-{b}", crits, ["C1"], 0.3, True, 1)
        for b in ("low", "moderate", "high")
    ] + [
        WeakQueryRecord("p2", "q2", "5", "Algebra", "low", "wq-low", crits, ["C1"], 0.3, True, 1),
    ]
    wq_path = tmp_path / "weak.jsonl"
    save_weak_queries_jsonl(recs, wq_path)
    loaded = load_weak_queries_jsonl(wq_path)
    assert len(loaded) == 4

    matched = build_matched_subset(loaded)
    assert len(matched) == 3
    assert {r.problem_id for r in matched} == {"p1"}
