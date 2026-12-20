#!/usr/bin/env python3
"""CLI runner for benchmark construction and fixed-start interactive evaluation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Set, Tuple

# Allow running directly without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from underspec_robustness.client import OpenAICompatibleClient
from underspec_robustness.config import (
    CANDIDATE_MODELS,
    DEFAULT_EXECUTION_CONFIG,
    MODEL_ROLES,
    OUTPUT_TOKEN_BUDGETS,
    ExecutionConfig,
)
from underspec_robustness.dataset import (
    Criterion,
    build_matched_subset,
    construct_weak_query,
    extract_criteria,
    load_math500_hf,
    load_math500_jsonl,
    load_weak_queries_jsonl,
    save_weak_queries_jsonl,
)
from underspec_robustness.runner import (
    append_run_record_jsonl,
    evaluate_interactive,
    evaluate_single_shot,
    load_run_records_jsonl,
)


def _simple_lexical_omission_detector(
    weak_query: str, criteria: List[Criterion]
) -> List[str]:
    """Fallback keyword-overlap omission detector for offline or custom runs."""
    q_tokens = set(weak_query.lower().split())
    omitted: List[str] = []
    for c in criteria:
        c_tokens = {w.strip(".,:;()[]") for w in c.description.lower().split() if len(w) > 3}
        if not c_tokens or len(q_tokens & c_tokens) / max(len(c_tokens), 1) < 0.35:
            omitted.append(c.criterion_id)
    return omitted


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Underspec-Robustness benchmark construction or interactive evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("evaluate", "construct"),
        default="evaluate",
        help="Pipeline stage to run (default: evaluate).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_EXECUTION_CONFIG.base_url,
        help="OpenAI-compatible API base URL (Groq, vLLM, Ollama, xAI, OpenAI).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (defaults to OPENAI_API_KEY or GROQ_API_KEY env var).",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Input JSONL (weak queries for evaluate; Math500 problems for construct).",
    )
    parser.add_argument(
        "--hf-dataset",
        default="HuggingFaceH4/MATH-500",
        help="Hugging Face dataset name when --input-jsonl is omitted in construct mode.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(CANDIDATE_MODELS),
        help="Candidate assistant models to evaluate.",
    )
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=list(OUTPUT_TOKEN_BUDGETS),
        help="Per-step maximum output-token budgets (T_max).",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        choices=("low", "moderate", "high"),
        default=["low", "moderate", "high"],
        help="Weakness bands to construct or evaluate.",
    )
    parser.add_argument(
        "--include-single-shot",
        action="store_true",
        help="Also run the fully specified single-shot reference condition.",
    )
    parser.add_argument(
        "--simulator-model",
        default=MODEL_ROLES["user_simulator"],
        help="User simulator model ID.",
    )
    parser.add_argument(
        "--judge-model",
        default=MODEL_ROLES["final_judge"],
        help="Final interaction judge model ID.",
    )
    parser.add_argument(
        "--construction-model",
        default=MODEL_ROLES["benchmark_construction"],
        help="Benchmark construction model ID.",
    )
    parser.add_argument(
        "--post-call-delay",
        type=float,
        default=DEFAULT_EXECUTION_CONFIG.post_call_delay_s,
        help="Delay in seconds after each API call (default: 2.0).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Optional cap on number of items to process.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("outputs/runs.jsonl"),
        help="Destination JSONL file.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (problem_id, band, model, token_budget) keys already in --output-jsonl.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned experimental grid and exit without making API calls.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    config = ExecutionConfig(
        base_url=args.base_url,
        post_call_delay_s=args.post_call_delay,
        output_budgets=tuple(args.budgets),
        candidate_models=tuple(args.models),
        model_roles={
            "benchmark_construction": args.construction_model,
            "user_simulator": args.simulator_model,
            "final_judge": args.judge_model,
        },
    )

    if args.dry_run:
        n_items = args.max_items if args.max_items is not None else 143
        if args.mode == "construct":
            total_calls = n_items * len(args.bands)
            print(
                f"[DRY RUN] Mode=construct | base_url={config.base_url} | "
                f"model={args.construction_model} | items={n_items} | "
                f"bands={args.bands} | planned_item_bands={total_calls}"
            )
        else:
            n_interactive = n_items * len(args.bands) * len(args.models) * len(args.budgets)
            n_single = (
                n_items * len(args.models) * len(args.budgets)
                if args.include_single_shot
                else 0
            )
            print(
                f"[DRY RUN] Mode=evaluate | base_url={config.base_url} | "
                f"models={args.models} | budgets={args.budgets} | bands={args.bands} | "
                f"interactive_runs={n_interactive} | single_shot_runs={n_single} | "
                f"total_runs={n_interactive + n_single}"
            )
        return 0

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        print(
            "Error: Provide --api-key or set OPENAI_API_KEY / GROQ_API_KEY.",
            file=sys.stderr,
        )
        return 2

    client = OpenAICompatibleClient(
        base_url=config.base_url,
        api_key=api_key,
        timeout_s=config.request_timeout_s,
        max_api_retries=config.max_api_retries,
        max_empty_retries=config.max_empty_retries,
        post_call_delay_s=config.post_call_delay_s,
        backoff_base_s=config.backoff_base_s,
    )

    if args.mode == "construct":
        problems = (
            load_math500_jsonl(args.input_jsonl)
            if args.input_jsonl is not None
            else load_math500_hf(args.hf_dataset)
        )
        if args.max_items is not None:
            problems = problems[: args.max_items]
        records = []
        for prob in problems:
            criteria = extract_criteria(
                prob,
                client=client,
                model=args.construction_model,
                max_tokens=config.construction_max_tokens,
            )
            for band in args.bands:
                rec = construct_weak_query(
                    prob,
                    criteria=criteria,
                    target_band_name=band,
                    client=client,
                    model=args.construction_model,
                    omission_detector=_simple_lexical_omission_detector,
                    max_attempts=config.max_generation_attempts,
                    max_tokens=config.construction_max_tokens,
                )
                records.append(rec)
        save_weak_queries_jsonl(records, args.output_jsonl)
        matched = build_matched_subset(records, required_bands=args.bands)
        print(
            f"Constructed {len(records)} records ({len(matched)} in matched subset) -> {args.output_jsonl}"
        )
        return 0

    if args.input_jsonl is None:
        print("Error: --input-jsonl is required in evaluate mode.", file=sys.stderr)
        return 2

    weak_items = [
        r for r in load_weak_queries_jsonl(args.input_jsonl) if r.accepted and r.band in args.bands
    ]
    if args.max_items is not None:
        allowed_ids = sorted({r.problem_id for r in weak_items})[: args.max_items]
        allowed_set = set(allowed_ids)
        weak_items = [r for r in weak_items if r.problem_id in allowed_set]

    completed_keys: Set[Tuple[str, str, str, int]] = set()
    if args.resume and args.output_jsonl.is_file():
        for prev in load_run_records_jsonl(args.output_jsonl):
            completed_keys.add((prev.problem_id, prev.band, prev.model, prev.token_budget))

    written = 0
    for model in args.models:
        for budget in args.budgets:
            for item in weak_items:
                key = (item.problem_id, item.band, model, budget)
                if key in completed_keys:
                    continue
                rec = evaluate_interactive(
                    item,
                    candidate_model=model,
                    token_budget=budget,
                    client=client,
                    config=config,
                )
                append_run_record_jsonl(rec, args.output_jsonl)
                written += 1

            if args.include_single_shot:
                seen_problems: Set[str] = set()
                for item in weak_items:
                    if item.problem_id in seen_problems:
                        continue
                    seen_problems.add(item.problem_id)
                    key = (item.problem_id, "single_shot", model, budget)
                    if key in completed_keys:
                        continue
                    rec = evaluate_single_shot(
                        item,
                        candidate_model=model,
                        token_budget=budget,
                        client=client,
                        config=config,
                    )
                    append_run_record_jsonl(rec, args.output_jsonl)
                    written += 1

    print(f"Completed {written} new runs -> {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
