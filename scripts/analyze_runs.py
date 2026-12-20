#!/usr/bin/env python3
"""Analyze JSONL evaluation logs and generate metrics, LaTeX tables, and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from underspec_robustness.plotting import generate_all_artifacts
from underspec_robustness.runner import load_run_records_jsonl


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute metrics, statistical tests, LaTeX tables, and figures from run logs."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Path to JSONL file produced by scripts/run_evaluation.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis"),
        help="Directory for JSON summary, LaTeX table, and PNG figures.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=10_000,
        help="Number of source-problem bootstrap resamples for 95%% CIs (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_run_records_jsonl(args.input_jsonl)
    if not records:
        print(f"No records found in {args.input_jsonl}", file=sys.stderr)
        return 1

    artifacts = generate_all_artifacts(
        records,
        args.output_dir,
        n_bootstrap=args.bootstrap_resamples,
        seed=args.seed,
    )
    report = json.loads(artifacts["report_json"].read_text(encoding="utf-8"))
    flips = report["ranking_flips"]
    print(f"Analyzed {report['total_runs']} runs across models={report['models']}, budgets={report['budgets']}")
    print(f"Ranking flips detected: {flips['has_ranking_flip']} ({len(flips['flips'])} flipped pairs)")
    for name, path in artifacts.items():
        print(f"  - {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
