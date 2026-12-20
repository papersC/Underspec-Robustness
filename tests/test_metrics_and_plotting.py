"""Unit tests for statistical metrics, ranking-flip detection, and plotting artifacts."""

from pathlib import Path

import pytest

from underspec_robustness.metrics import (
    completion_adjusted_decomposition,
    compute_full_report,
    detect_ranking_flips,
    holm_bonferroni_adjust,
    paired_weakness_contrast,
    summarize_records,
)
from underspec_robustness.plotting import generate_all_artifacts
from underspec_robustness.runner import RunRecord


def _make_record(
    pid: str,
    model: str,
    band: str,
    budget: int,
    outcome: str,
    turns: int | None = 1,
) -> RunRecord:
    completed = outcome != "runtime_failure"
    correct = outcome == "success"
    return RunRecord(
        problem_id=pid,
        category="Algebra",
        band=band,
        model=model,
        token_budget=budget,
        outcome=outcome,
        completed=completed,
        final_answer_present=completed,
        mathematically_correct=correct,
        termination_type="explicit_final_answer" if completed else "runtime_failure",
        first_response_type="non_final_response" if completed else "runtime_failure",
        operational_turns=turns if completed else None,
        candidate_input_tokens=400,
        candidate_output_tokens=200,
        failure_category=None if completed else "empty_output_truncated",
    )


def test_completion_adjusted_decomposition_exact_identity():
    # Low: 8/10 completed, 6/8 correct -> end-to-end 0.60
    low = (
        [_make_record(f"p{i}", "mA", "low", 4096, "success") for i in range(6)]
        + [_make_record(f"p{i}", "mA", "low", 4096, "unsuccessful_completed") for i in range(6, 8)]
        + [_make_record(f"p{i}", "mA", "low", 4096, "runtime_failure") for i in range(8, 10)]
    )
    # High: 5/10 completed, 4/5 correct -> end-to-end 0.40
    high = (
        [_make_record(f"p{i}", "mA", "high", 4096, "success") for i in range(4)]
        + [_make_record(f"p{i}", "mA", "high", 4096, "unsuccessful_completed") for i in range(4, 5)]
        + [_make_record(f"p{i}", "mA", "high", 4096, "runtime_failure") for i in range(5, 10)]
    )
    dec = completion_adjusted_decomposition(low, high)
    assert dec["total_success_diff"] == pytest.approx(0.20, abs=1e-9)
    assert (
        dec["completion_associated_component"] + dec["conditional_associated_component"]
    ) == pytest.approx(dec["total_success_diff"], abs=1e-9)


def test_holm_bonferroni_and_paired_contrast():
    adj = holm_bonferroni_adjust([0.001, 0.04, 0.03, 0.20])
    assert adj[0] == pytest.approx(0.004)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.20)

    low = [_make_record(f"p{i}", "mB", "low", 8192, "success") for i in range(20)]
    high = (
        [_make_record(f"p{i}", "mB", "high", 8192, "success") for i in range(8)]
        + [_make_record(f"p{i}", "mB", "high", 8192, "unsuccessful_completed") for i in range(8, 20)]
    )
    res = paired_weakness_contrast(low, high, n_bootstrap=1000, seed=123)
    assert res["n_paired"] == 20
    assert res["diff_a_minus_b"] == pytest.approx(0.60)
    assert res["mcnemar_p"] < 0.001
    assert res["ci_95_low"] > 0.30


def test_ranking_flip_detection_and_artifact_generation(tmp_path: Path):
    records = []
    # Budget 256: Qwen3-32B (80%) > GPT-OSS-20B (20%)
    # Budget 8192: GPT-OSS-20B (90%) > Qwen3-32B (50%)
    for i in range(10):
        for band in ("low", "high"):
            records.append(
                _make_record(
                    f"p{i}",
                    "openai/gpt-oss-20b",
                    band,
                    256,
                    "success" if i < 2 else "runtime_failure",
                )
            )
            records.append(
                _make_record(
                    f"p{i}",
                    "qwen/qwen3-32b",
                    band,
                    256,
                    "success" if i < 8 else "unsuccessful_completed",
                )
            )
            records.append(
                _make_record(
                    f"p{i}",
                    "openai/gpt-oss-20b",
                    band,
                    8192,
                    "success" if i < 9 else "unsuccessful_completed",
                )
            )
            records.append(
                _make_record(
                    f"p{i}",
                    "qwen/qwen3-32b",
                    band,
                    8192,
                    "success" if i < 5 else "unsuccessful_completed",
                )
            )

    flips = detect_ranking_flips(records)
    assert flips["has_ranking_flip"] is True
    assert len(flips["flips"]) == 1
    assert flips["flips"][0]["budget_low"] == 256
    assert flips["flips"][0]["budget_high"] == 8192

    summary = summarize_records(records)
    assert summary["n"] == len(records)

    report = compute_full_report(records, n_bootstrap=500, seed=7)
    assert report["total_runs"] == len(records)

    artifacts = generate_all_artifacts(records, tmp_path / "analysis", n_bootstrap=500, seed=7)
    for key, path in artifacts.items():
        assert path.is_file(), f"Missing artifact: {key}"
        assert path.stat().st_size > 0
