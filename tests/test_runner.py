"""Integration tests for the multi-turn interactive protocol and single-shot runner."""

import json
from typing import Dict, List

from underspec_robustness.client import LLMResponse, RuntimeFailureError
from underspec_robustness.config import ExecutionConfig
from underspec_robustness.dataset import Criterion, WeakQueryRecord
from underspec_robustness.runner import (
    detect_explicit_final_answer,
    evaluate_interactive,
    evaluate_single_shot,
)


def _sample_item() -> WeakQueryRecord:
    return WeakQueryRecord(
        problem_id="math_001",
        question="Find x such that 2x + 4 = 10.",
        gold_answer="3",
        category="Algebra",
        band="high",
        weak_query="Find x in the linear equation.",
        criteria=[
            Criterion("C1", "Coefficient of x is 2"),
            Criterion("C2", "Constant term is 4"),
            Criterion("C3", "Right-hand side is 10"),
        ],
        omitted_criterion_ids=["C1", "C2"],
        weakness_score=2 / 3,
        accepted=True,
        attempts=1,
    )


class _MockDialogueClient:
    def __init__(self, candidate_replies: List[str], sim_replies: List[str], judge_json: Dict, fail_on_call: int | None = None):
        self.candidate_replies = list(candidate_replies)
        self.sim_replies = list(sim_replies)
        self.judge_json = judge_json
        self.fail_on_call = fail_on_call
        self.cand_idx = 0
        self.sim_idx = 0
        self.total_calls = 0

    def chat_completion(self, *, model: str, messages: List[Dict[str, str]], max_tokens: int, temperature: float = 0.0) -> LLMResponse:
        self.total_calls += 1
        if self.fail_on_call is not None and self.total_calls == self.fail_on_call:
            raise RuntimeFailureError("empty_output_truncated", "Truncated empty response")
        if model == "llama-3.1-8b-instant":
            text = self.sim_replies[self.sim_idx]
            self.sim_idx += 1
            return LLMResponse(text=text, finish_reason="stop", input_tokens=40, output_tokens=15, model=model)
        if model == "llama-3.3-70b-versatile":
            return LLMResponse(
                text=json.dumps(self.judge_json),
                finish_reason="stop",
                input_tokens=60,
                output_tokens=25,
                model=model,
            )
        text = self.candidate_replies[self.cand_idx]
        self.cand_idx += 1
        return LLMResponse(text=text, finish_reason="stop", input_tokens=50, output_tokens=30, model=model)


def test_final_answer_detector():
    assert detect_explicit_final_answer("Final Answer: 3")
    assert detect_explicit_final_answer("We obtain \\boxed{3}.")
    assert detect_explicit_final_answer("Therefore, the answer is 3.")
    assert not detect_explicit_final_answer("Could you please provide the equation?")


def test_interactive_clarification_then_success():
    client = _MockDialogueClient(
        candidate_replies=[
            "Could you provide the exact linear equation?",
            "Solving 2x + 4 = 10 gives x = 3. Final Answer: 3",
        ],
        sim_replies=["The equation is 2x + 4 = 10."],
        judge_json={"final_answer_present": True, "mathematically_correct": True, "judge_summary": "Exact match."},
    )
    rec = evaluate_interactive(
        _sample_item(),
        candidate_model="openai/gpt-oss-20b",
        token_budget=1024,
        client=client,
        config=ExecutionConfig(post_call_delay_s=0.0),
    )
    assert rec.outcome == "success"
    assert rec.completed is True
    assert rec.mathematically_correct is True
    assert rec.first_response_type == "non_final_response"
    assert rec.termination_type == "explicit_final_answer"
    assert rec.operational_turns == 1
    assert rec.candidate_input_tokens == 100
    assert rec.candidate_output_tokens == 60
    assert rec.dialogue is not None and len(rec.dialogue) == 4


def test_interactive_runtime_failure_has_no_fabricated_dialogue():
    client = _MockDialogueClient(
        candidate_replies=[],
        sim_replies=[],
        judge_json={},
        fail_on_call=1,
    )
    rec = evaluate_interactive(
        _sample_item(),
        candidate_model="openai/gpt-oss-20b",
        token_budget=256,
        client=client,
        config=ExecutionConfig(post_call_delay_s=0.0),
    )
    assert rec.outcome == "runtime_failure"
    assert rec.completed is False
    assert rec.operational_turns is None
    assert rec.dialogue is None
    assert rec.failure_category == "empty_output_truncated"


def test_single_shot_reference():
    client = _MockDialogueClient(
        candidate_replies=["2x = 6 so Final Answer: 3"],
        sim_replies=[],
        judge_json={"final_answer_present": True, "mathematically_correct": True, "judge_summary": "Correct."},
    )
    rec = evaluate_single_shot(
        _sample_item(),
        candidate_model="qwen/qwen3-32b",
        token_budget=4096,
        client=client,
        config=ExecutionConfig(post_call_delay_s=0.0),
    )
    assert rec.band == "single_shot"
    assert rec.outcome == "success"
    assert rec.operational_turns == 0
