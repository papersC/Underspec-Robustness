"""Fixed-start multi-turn interactive & single-shot evaluation loop (Section 3.5)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .client import LLMClient, RuntimeFailureError
from .config import ExecutionConfig
from .dataset import Criterion, WeakQueryRecord, extract_json_object
from .prompts import load_prompt, render_prompt

_FINAL_ANSWER_PATTERNS = (
    re.compile(r"(?i)\bfinal\s+answer\s*[:\-]"),
    re.compile(r"(?i)\bthe\s+final\s+answer\s+is\b"),
    re.compile(r"(?i)\btherefore,\s+the\s+answer\s+is\b"),
    re.compile(r"(?i)\bthus,\s+the\s+answer\s+is\b"),
    re.compile(r"\\boxed\s*\{"),
)


def detect_explicit_final_answer(text: str) -> bool:
    """Rule-based detector for an explicit final-answer signal in a candidate reply."""
    if not text or not text.strip():
        return False
    return any(pat.search(text) is not None for pat in _FINAL_ANSWER_PATTERNS)


def format_criteria_block(criteria: Sequence[Criterion]) -> str:
    if not criteria:
        return "None"
    return "\n".join(f"- {c.criterion_id}: {c.description}" for c in criteria)


def format_dialogue_history(dialogue: Sequence[Dict[str, str]]) -> str:
    if not dialogue:
        return "(empty)"
    lines = []
    for turn in dialogue:
        role_label = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{role_label}: {turn['content']}")
    return "\n\n".join(lines)


@dataclass
class RunRecord:
    """Schema for a single evaluated (problem, band, model, token_budget) run."""

    problem_id: str
    category: str
    band: str  # "low", "moderate", "high", or "single_shot"
    model: str
    token_budget: int
    outcome: str  # "success", "unsuccessful_completed", "runtime_failure"
    completed: bool
    final_answer_present: bool
    mathematically_correct: bool
    termination_type: str  # "explicit_final_answer", "max_turns_reached", "runtime_failure"
    first_response_type: str  # "direct_final_answer", "non_final_response", "runtime_failure"
    operational_turns: Optional[int]
    candidate_input_tokens: int
    candidate_output_tokens: int
    truncated_steps: int = 0
    failure_category: Optional[str] = None
    failure_message: Optional[str] = None
    judge_summary: Optional[str] = None
    weakness_score: Optional[float] = None
    omitted_count: Optional[int] = None
    total_criteria: Optional[int] = None
    dialogue: Optional[List[Dict[str, str]]] = field(default=None)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunRecord":
        return cls(**data)


def append_run_record_jsonl(record: RunRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_run_records_jsonl(path: Path) -> List[RunRecord]:
    records: List[RunRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(RunRecord.from_dict(json.loads(line)))
    return records


def _judge_dialogue(
    *,
    original_question: str,
    gold_answer: str,
    dialogue: Sequence[Dict[str, str]],
    client: LLMClient,
    judge_model: str,
    judge_max_tokens: int,
    prompts_dir: Path | None = None,
) -> Dict[str, Any]:
    judge_system = load_prompt("final_interaction_judge", prompts_dir=prompts_dir)
    user_payload = (
        f"Original fully specified source question:\n{original_question}\n\n"
        f"Gold answer:\n{gold_answer}\n\n"
        f"Full dialogue:\n{format_dialogue_history(dialogue)}"
    )
    resp = client.chat_completion(
        model=judge_model,
        messages=[
            {"role": "system", "content": judge_system},
            {"role": "user", "content": user_payload},
        ],
        max_tokens=judge_max_tokens,
        temperature=0.0,
    )
    parsed = extract_json_object(resp.text)
    final_present = bool(parsed.get("final_answer_present", False))
    correct = bool(parsed.get("mathematically_correct", False)) and final_present
    return {
        "final_answer_present": final_present,
        "mathematically_correct": correct,
        "judge_summary": str(parsed.get("judge_summary", "")),
    }


def evaluate_interactive(
    item: WeakQueryRecord,
    *,
    candidate_model: str,
    token_budget: int,
    client: LLMClient,
    config: ExecutionConfig = ExecutionConfig(),
    prompts_dir: Path | None = None,
) -> RunRecord:
    """Run the fixed-start interactive protocol for one (item, model, token_budget)."""
    cand_system = load_prompt("candidate_assistant_system", prompts_dir=prompts_dir)
    sim_system = load_prompt("user_simulator_system", prompts_dir=prompts_dir)
    sim_model = config.model_roles["user_simulator"]
    judge_model = config.model_roles["final_judge"]

    dialogue: List[Dict[str, str]] = [{"role": "user", "content": item.weak_query}]
    cand_messages: List[Dict[str, str]] = [
        {"role": "system", "content": cand_system},
        {"role": "user", "content": item.weak_query},
    ]

    cand_in_tokens = 0
    cand_out_tokens = 0
    truncated_steps = 0
    operational_turns = 0
    first_response_type = "runtime_failure"
    termination_type = "max_turns_reached"

    for turn_idx in range(1, config.max_interactive_turns + 1):
        try:
            cand_resp = client.chat_completion(
                model=candidate_model,
                messages=cand_messages,
                max_tokens=token_budget,
                temperature=config.temperature,
            )
        except RuntimeFailureError as exc:
            # Per Section 3.5: failed runs do not retain dialogue histories or artificial counts.
            return RunRecord(
                problem_id=item.problem_id,
                category=item.category,
                band=item.band,
                model=candidate_model,
                token_budget=token_budget,
                outcome="runtime_failure",
                completed=False,
                final_answer_present=False,
                mathematically_correct=False,
                termination_type="runtime_failure",
                first_response_type="runtime_failure" if turn_idx == 1 else first_response_type,
                operational_turns=None,
                candidate_input_tokens=cand_in_tokens,
                candidate_output_tokens=cand_out_tokens,
                truncated_steps=truncated_steps,
                failure_category=exc.category,
                failure_message=str(exc),
                weakness_score=item.weakness_score,
                omitted_count=item.omitted_count,
                total_criteria=item.total_criteria,
                dialogue=None,
            )

        cand_in_tokens += cand_resp.input_tokens
        cand_out_tokens += cand_resp.output_tokens
        if cand_resp.truncated:
            truncated_steps += 1

        dialogue.append({"role": "assistant", "content": cand_resp.text})
        cand_messages.append({"role": "assistant", "content": cand_resp.text})

        has_final = detect_explicit_final_answer(cand_resp.text)
        if turn_idx == 1:
            first_response_type = (
                "direct_final_answer" if has_final else "non_final_response"
            )

        if has_final:
            termination_type = "explicit_final_answer"
            break

        if turn_idx >= config.max_interactive_turns:
            termination_type = "max_turns_reached"
            break

        # Non-final response routed to grounded user simulator -> operational turn.
        sim_turn_prompt = render_prompt(
            "user_simulator_turn",
            {
                "ORIGINAL_QUESTION": item.question,
                "QUERY_SPECIFICATION_CRITERIA": format_criteria_block(item.criteria),
                "WEAK_INITIAL_QUERY": item.weak_query,
                "DIALOGUE_HISTORY": format_dialogue_history(dialogue[:-1]),
                "LATEST_ASSISTANT_MESSAGE": cand_resp.text,
            },
            prompts_dir=prompts_dir,
        )
        try:
            sim_resp = client.chat_completion(
                model=sim_model,
                messages=[
                    {"role": "system", "content": sim_system},
                    {"role": "user", "content": sim_turn_prompt},
                ],
                max_tokens=config.simulator_max_tokens,
                temperature=config.temperature,
            )
        except RuntimeFailureError as exc:
            return RunRecord(
                problem_id=item.problem_id,
                category=item.category,
                band=item.band,
                model=candidate_model,
                token_budget=token_budget,
                outcome="runtime_failure",
                completed=False,
                final_answer_present=False,
                mathematically_correct=False,
                termination_type="runtime_failure",
                first_response_type=first_response_type,
                operational_turns=None,
                candidate_input_tokens=cand_in_tokens,
                candidate_output_tokens=cand_out_tokens,
                truncated_steps=truncated_steps,
                failure_category=f"simulator_{exc.category}",
                failure_message=str(exc),
                weakness_score=item.weakness_score,
                omitted_count=item.omitted_count,
                total_criteria=item.total_criteria,
                dialogue=None,
            )

        operational_turns += 1
        dialogue.append({"role": "user", "content": sim_resp.text})
        cand_messages.append({"role": "user", "content": sim_resp.text})

    # Judge completed dialogue
    try:
        verdict = _judge_dialogue(
            original_question=item.question,
            gold_answer=item.gold_answer,
            dialogue=dialogue,
            client=client,
            judge_model=judge_model,
            judge_max_tokens=config.judge_max_tokens,
            prompts_dir=prompts_dir,
        )
    except (RuntimeFailureError, ValueError) as exc:
        cat = exc.category if isinstance(exc, RuntimeFailureError) else "judge_invalid_json"
        return RunRecord(
            problem_id=item.problem_id,
            category=item.category,
            band=item.band,
            model=candidate_model,
            token_budget=token_budget,
            outcome="runtime_failure",
            completed=False,
            final_answer_present=False,
            mathematically_correct=False,
            termination_type="runtime_failure",
            first_response_type=first_response_type,
            operational_turns=None,
            candidate_input_tokens=cand_in_tokens,
            candidate_output_tokens=cand_out_tokens,
            truncated_steps=truncated_steps,
            failure_category=f"judge_{cat}",
            failure_message=str(exc),
            weakness_score=item.weakness_score,
            omitted_count=item.omitted_count,
            total_criteria=item.total_criteria,
            dialogue=None,
        )

    correct = bool(verdict["mathematically_correct"])
    outcome = "success" if correct else "unsuccessful_completed"
    return RunRecord(
        problem_id=item.problem_id,
        category=item.category,
        band=item.band,
        model=candidate_model,
        token_budget=token_budget,
        outcome=outcome,
        completed=True,
        final_answer_present=bool(verdict["final_answer_present"]),
        mathematically_correct=correct,
        termination_type=termination_type,
        first_response_type=first_response_type,
        operational_turns=operational_turns,
        candidate_input_tokens=cand_in_tokens,
        candidate_output_tokens=cand_out_tokens,
        truncated_steps=truncated_steps,
        judge_summary=verdict["judge_summary"],
        weakness_score=item.weakness_score,
        omitted_count=item.omitted_count,
        total_criteria=item.total_criteria,
        dialogue=dialogue,
    )


def evaluate_single_shot(
    item: WeakQueryRecord,
    *,
    candidate_model: str,
    token_budget: int,
    client: LLMClient,
    config: ExecutionConfig = ExecutionConfig(),
    prompts_dir: Path | None = None,
) -> RunRecord:
    """Evaluate the fully specified single-shot reference condition (1 turn)."""
    cand_system = load_prompt("candidate_assistant_system", prompts_dir=prompts_dir)
    judge_model = config.model_roles["final_judge"]

    dialogue: List[Dict[str, str]] = [{"role": "user", "content": item.question}]
    try:
        cand_resp = client.chat_completion(
            model=candidate_model,
            messages=[
                {"role": "system", "content": cand_system},
                {"role": "user", "content": item.question},
            ],
            max_tokens=token_budget,
            temperature=config.temperature,
        )
    except RuntimeFailureError as exc:
        return RunRecord(
            problem_id=item.problem_id,
            category=item.category,
            band="single_shot",
            model=candidate_model,
            token_budget=token_budget,
            outcome="runtime_failure",
            completed=False,
            final_answer_present=False,
            mathematically_correct=False,
            termination_type="runtime_failure",
            first_response_type="runtime_failure",
            operational_turns=None,
            candidate_input_tokens=0,
            candidate_output_tokens=0,
            truncated_steps=0,
            failure_category=exc.category,
            failure_message=str(exc),
            weakness_score=0.0,
            omitted_count=0,
            total_criteria=item.total_criteria,
            dialogue=None,
        )

    dialogue.append({"role": "assistant", "content": cand_resp.text})
    has_final = detect_explicit_final_answer(cand_resp.text)

    try:
        verdict = _judge_dialogue(
            original_question=item.question,
            gold_answer=item.gold_answer,
            dialogue=dialogue,
            client=client,
            judge_model=judge_model,
            judge_max_tokens=config.judge_max_tokens,
            prompts_dir=prompts_dir,
        )
    except (RuntimeFailureError, ValueError) as exc:
        cat = exc.category if isinstance(exc, RuntimeFailureError) else "judge_invalid_json"
        return RunRecord(
            problem_id=item.problem_id,
            category=item.category,
            band="single_shot",
            model=candidate_model,
            token_budget=token_budget,
            outcome="runtime_failure",
            completed=False,
            final_answer_present=False,
            mathematically_correct=False,
            termination_type="runtime_failure",
            first_response_type="direct_final_answer" if has_final else "non_final_response",
            operational_turns=None,
            candidate_input_tokens=cand_resp.input_tokens,
            candidate_output_tokens=cand_resp.output_tokens,
            truncated_steps=1 if cand_resp.truncated else 0,
            failure_category=f"judge_{cat}",
            failure_message=str(exc),
            weakness_score=0.0,
            omitted_count=0,
            total_criteria=item.total_criteria,
            dialogue=None,
        )

    correct = bool(verdict["mathematically_correct"])
    return RunRecord(
        problem_id=item.problem_id,
        category=item.category,
        band="single_shot",
        model=candidate_model,
        token_budget=token_budget,
        outcome="success" if correct else "unsuccessful_completed",
        completed=True,
        final_answer_present=bool(verdict["final_answer_present"]),
        mathematically_correct=correct,
        termination_type="explicit_final_answer" if has_final else "max_turns_reached",
        first_response_type="direct_final_answer" if has_final else "non_final_response",
        operational_turns=0,
        candidate_input_tokens=cand_resp.input_tokens,
        candidate_output_tokens=cand_resp.output_tokens,
        truncated_steps=1 if cand_resp.truncated else 0,
        judge_summary=verdict["judge_summary"],
        weakness_score=0.0,
        omitted_count=0,
        total_criteria=item.total_criteria,
        dialogue=dialogue,
    )
