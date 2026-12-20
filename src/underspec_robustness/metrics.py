"""Outcome metrics, completion-adjusted decompositions, McNemar/Holm tests, and ranking-flip analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from .config import DEFAULT_PRICING, ModelPricing
from .runner import RunRecord


def classify_outcome(record: RunRecord) -> str:
    """Return one of the three mutually exclusive run outcomes (Section 5.4)."""
    if not record.completed or record.outcome == "runtime_failure":
        return "runtime_failure"
    if record.mathematically_correct:
        return "success"
    return "unsuccessful_completed"


def summarize_records(
    records: Sequence[RunRecord],
    pricing: Mapping[str, ModelPricing] = DEFAULT_PRICING,
) -> Dict[str, Any]:
    """Compute end-to-end success, completion reliability, turns, and cost metrics."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "end_to_end_success_rate": 0.0,
            "completion_rate": 0.0,
            "conditional_success_rate": 0.0,
            "runtime_failure_rate": 0.0,
            "unsuccessful_completed_rate": 0.0,
            "mean_operational_turns": 0.0,
            "mean_input_tokens": 0.0,
            "mean_output_tokens": 0.0,
            "mean_cost_usd": 0.0,
            "failure_categories": {},
            "first_response_profile": {},
            "termination_profile": {},
        }

    outcomes = Counter(classify_outcome(r) for r in records)
    n_success = outcomes["success"]
    n_unsucc = outcomes["unsuccessful_completed"]
    n_fail = outcomes["runtime_failure"]
    n_comp = n_success + n_unsucc

    turns = [r.operational_turns for r in records if r.operational_turns is not None]
    fail_cats = Counter(
        r.failure_category or "unknown"
        for r in records
        if classify_outcome(r) == "runtime_failure"
    )
    first_resp = Counter(r.first_response_type for r in records)
    term_prof = Counter(r.termination_type for r in records)

    costs: List[float] = []
    for r in records:
        p = pricing.get(r.model)
        if p is not None:
            costs.append(p.compute_cost_usd(r.candidate_input_tokens, r.candidate_output_tokens))

    return {
        "n": n,
        "end_to_end_success_rate": n_success / n,
        "completion_rate": n_comp / n,
        "conditional_success_rate": (n_success / n_comp) if n_comp > 0 else 0.0,
        "runtime_failure_rate": n_fail / n,
        "unsuccessful_completed_rate": n_unsucc / n,
        "mean_operational_turns": float(np.mean(turns)) if turns else 0.0,
        "mean_input_tokens": float(np.mean([r.candidate_input_tokens for r in records])),
        "mean_output_tokens": float(np.mean([r.candidate_output_tokens for r in records])),
        "mean_cost_usd": float(np.mean(costs)) if costs else 0.0,
        "failure_categories": dict(fail_cats),
        "first_response_profile": {k: v / n for k, v in first_resp.items()},
        "termination_profile": {k: v / n for k, v in term_prof.items()},
    }


def completion_adjusted_decomposition(
    records_a: Sequence[RunRecord],
    records_b: Sequence[RunRecord],
) -> Dict[str, float]:
    """Decompose Delta_total = P(S_a) - P(S_b) into completion vs. conditional-success parts.

    Using exact symmetric Kitagawa/Shapley decomposition:
        p_a * c_a - p_b * c_b = 0.5*(c_a + c_b)*(p_a - p_b) + 0.5*(p_a + p_b)*(c_a - c_b)
    where p = P(completed) and c = P(success | completed).
    """
    sa = summarize_records(records_a)
    sb = summarize_records(records_b)
    p_a, c_a = sa["completion_rate"], sa["conditional_success_rate"]
    p_b, c_b = sb["completion_rate"], sb["conditional_success_rate"]

    total_diff = sa["end_to_end_success_rate"] - sb["end_to_end_success_rate"]
    completion_diff = p_a - p_b
    conditional_diff = c_a - c_b
    completion_component = 0.5 * (c_a + c_b) * completion_diff
    conditional_component = 0.5 * (p_a + p_b) * conditional_diff

    return {
        "total_success_diff": float(total_diff),
        "completion_rate_diff": float(completion_diff),
        "conditional_success_diff": float(conditional_diff),
        "completion_associated_component": float(completion_component),
        "conditional_associated_component": float(conditional_component),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down multiplicity correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        val = min(1.0, pval * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_weakness_contrast(
    records_a: Sequence[RunRecord],
    records_b: Sequence[RunRecord],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired source-problem contrast (condition A minus condition B) with exact McNemar & bootstrap CI."""
    map_a = {r.problem_id: r for r in records_a}
    map_b = {r.problem_id: r for r in records_b}
    common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
    n = len(common_ids)
    if n == 0:
        raise ValueError("No overlapping problem_ids between condition A and condition B.")

    y_a = np.array(
        [1.0 if classify_outcome(map_a[pid]) == "success" else 0.0 for pid in common_ids],
        dtype=float,
    )
    y_b = np.array(
        [1.0 if classify_outcome(map_b[pid]) == "success" else 0.0 for pid in common_ids],
        dtype=float,
    )
    diffs = y_a - y_b
    point_diff = float(np.mean(diffs))

    # Exact two-sided McNemar test on discordant pairs (n10 vs n01)
    n10 = int(np.sum((y_a == 1.0) & (y_b == 0.0)))
    n01 = int(np.sum((y_a == 0.0) & (y_b == 1.0)))
    discordant = n10 + n01
    if discordant == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)

    # Source-problem bootstrap 95% CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    decomp = completion_adjusted_decomposition(
        [map_a[pid] for pid in common_ids],
        [map_b[pid] for pid in common_ids],
    )

    return {
        "n_paired": n,
        "diff_a_minus_b": point_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "discordant_a_only": n10,
        "discordant_b_only": n01,
        "mcnemar_p": mcnemar_p,
        "decomposition": decomp,
    }


def detect_ranking_flips(
    records: Sequence[RunRecord],
    *,
    interactive_bands: Sequence[str] = ("low", "moderate", "high"),
    min_margin: float = 0.0,
) -> Dict[str, Any]:
    """Detect model ordering reversals across output-token budgets (Section 5.4)."""
    grouped: Dict[Tuple[int, str], List[RunRecord]] = defaultdict(list)
    for r in records:
        if r.band in interactive_bands:
            grouped[(r.token_budget, r.model)].append(r)

    budgets = sorted({b for b, _ in grouped.keys()})
    rankings_by_budget: Dict[int, List[Dict[str, Any]]] = {}
    scores_by_budget: Dict[int, Dict[str, float]] = {}

    for budget in budgets:
        models_at_b = sorted({m for b, m in grouped.keys() if b == budget})
        entries = []
        score_map: Dict[str, float] = {}
        for model in models_at_b:
            s = summarize_records(grouped[(budget, model)])["end_to_end_success_rate"]
            entries.append({"model": model, "mean_interactive_success": s})
            score_map[model] = s
        entries.sort(key=lambda e: (-e["mean_interactive_success"], e["model"]))
        rankings_by_budget[budget] = entries
        scores_by_budget[budget] = score_map

    flips: List[Dict[str, Any]] = []
    for i, b1 in enumerate(budgets):
        for b2 in budgets[i + 1 :]:
            common_models = sorted(
                set(scores_by_budget[b1].keys()) & set(scores_by_budget[b2].keys())
            )
            for idx_a, m_a in enumerate(common_models):
                for m_b in common_models[idx_a + 1 :]:
                    d1 = scores_by_budget[b1][m_a] - scores_by_budget[b1][m_b]
                    d2 = scores_by_budget[b2][m_a] - scores_by_budget[b2][m_b]
                    if (d1 > min_margin and d2 < -min_margin) or (
                        d1 < -min_margin and d2 > min_margin
                    ):
                        flips.append(
                            {
                                "budget_low": b1,
                                "budget_high": b2,
                                "model_a": m_a,
                                "model_b": m_b,
                                "diff_at_low_budget": float(d1),
                                "diff_at_high_budget": float(d2),
                            }
                        )

    return {
        "budgets": budgets,
        "rankings_by_budget": rankings_by_budget,
        "has_ranking_flip": len(flips) > 0,
        "flips": flips,
    }


def compute_full_report(
    records: Sequence[RunRecord],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    pricing: Mapping[str, ModelPricing] = DEFAULT_PRICING,
) -> Dict[str, Any]:
    """Build complete structured evaluation report across models, bands, and budgets."""
    by_cell: Dict[Tuple[str, str, int], List[RunRecord]] = defaultdict(list)
    by_model_budget: Dict[Tuple[str, int], List[RunRecord]] = defaultdict(list)

    for r in records:
        by_cell[(r.model, r.band, r.token_budget)].append(r)
        if r.band in ("low", "moderate", "high"):
            by_model_budget[(r.model, r.token_budget)].append(r)

    cell_summaries = {
        f"{m}|{b}|{t}": summarize_records(recs, pricing=pricing)
        for (m, b, t), recs in sorted(by_cell.items())
    }
    interactive_mean_summaries = {
        f"{m}|{t}": summarize_records(recs, pricing=pricing)
        for (m, t), recs in sorted(by_model_budget.items())
    }

    # Paired Low vs High contrasts per (model, budget) with Holm correction within each model
    models = sorted({r.model for r in records})
    budgets = sorted({r.token_budget for r in records})
    paired_low_vs_high: Dict[str, Dict[str, Any]] = {}
    for m in models:
        raw_contrasts: List[Tuple[int, Dict[str, Any]]] = []
        for t in budgets:
            low_recs = by_cell.get((m, "low", t), [])
            high_recs = by_cell.get((m, "high", t), [])
            if low_recs and high_recs:
                common = {r.problem_id for r in low_recs} & {r.problem_id for r in high_recs}
                if common:
                    raw_contrasts.append(
                        (
                            t,
                            paired_weakness_contrast(
                                low_recs, high_recs, n_bootstrap=n_bootstrap, seed=seed
                            ),
                        )
                    )
        adj_p = holm_bonferroni_adjust([c["mcnemar_p"] for _, c in raw_contrasts])
        for (t, contrast), hp in zip(raw_contrasts, adj_p):
            contrast["holm_adjusted_p"] = hp
            paired_low_vs_high[f"{m}|{t}"] = contrast

    return {
        "total_runs": len(records),
        "models": models,
        "budgets": budgets,
        "cell_summaries": cell_summaries,
        "interactive_mean_summaries": interactive_mean_summaries,
        "paired_low_vs_high": paired_low_vs_high,
        "ranking_flips": detect_ranking_flips(records),
    }
