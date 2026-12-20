"""Publication figure and LaTeX table generation from JSONL evaluation logs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DEFAULT_PRICING, ModelPricing
from .metrics import compute_full_report, summarize_records
from .runner import RunRecord


def _group_interactive(
    records: Sequence[RunRecord],
) -> Tuple[List[str], List[int], Dict[Tuple[str, int], List[RunRecord]]]:
    grouped: Dict[Tuple[str, int], List[RunRecord]] = defaultdict(list)
    for r in records:
        if r.band in ("low", "moderate", "high"):
            grouped[(r.model, r.token_budget)].append(r)
    models = sorted({m for m, _ in grouped.keys()})
    budgets = sorted({b for _, b in grouped.keys()})
    return models, budgets, grouped


def plot_mean_success_by_budget(records: Sequence[RunRecord], out_path: Path) -> Path:
    """Plot mean interactive task-success rate across output-token budgets."""
    models, budgets, grouped = _group_interactive(records)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(budgets))
    markers = ["o", "s", "^", "D", "v"]

    for idx, m in enumerate(models):
        ys = [
            100.0 * summarize_records(grouped[(m, b)])["end_to_end_success_rate"]
            if (m, b) in grouped
            else np.nan
            for b in budgets
        ]
        ax.plot(x, ys, marker=markers[idx % len(markers)], linewidth=2.0, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Maximum output tokens ($T_{\\max}$)")
    ax.set_ylabel("Mean interactive success rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_runtime_failure_by_budget(records: Sequence[RunRecord], out_path: Path) -> Path:
    """Plot mean interactive runtime-failure rate across output-token budgets."""
    models, budgets, grouped = _group_interactive(records)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(budgets))
    markers = ["o", "s", "^", "D", "v"]

    for idx, m in enumerate(models):
        ys = [
            100.0 * summarize_records(grouped[(m, b)])["runtime_failure_rate"]
            if (m, b) in grouped
            else np.nan
            for b in budgets
        ]
        ax.plot(x, ys, marker=markers[idx % len(markers)], linewidth=2.0, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Maximum output tokens ($T_{\\max}$)")
    ax.set_ylabel("Mean runtime-failure rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_cost_efficiency(
    records: Sequence[RunRecord],
    out_path: Path,
    pricing: Mapping[str, ModelPricing] = DEFAULT_PRICING,
) -> Path:
    """Plot mean interactive success rate versus candidate inference cost per item."""
    models, budgets, grouped = _group_interactive(records)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    markers = ["o", "s", "^", "D", "v"]

    for idx, m in enumerate(models):
        xs: List[float] = []
        ys: List[float] = []
        for b in budgets:
            if (m, b) in grouped:
                s = summarize_records(grouped[(m, b)], pricing=pricing)
                xs.append(s["mean_cost_usd"] * 1000.0)
                ys.append(s["end_to_end_success_rate"] * 100.0)
        if xs:
            ax.plot(xs, ys, marker=markers[idx % len(markers)], linewidth=2.0, label=m)

    ax.set_xlabel("Inference cost per item (USD $\\times 10^{-3}$)")
    ax.set_ylabel("Mean interactive success rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_latex_summary_table(
    records: Sequence[RunRecord],
    pricing: Mapping[str, ModelPricing] = DEFAULT_PRICING,
) -> str:
    """Generate a booktabs LaTeX table summarizing interactive metrics per (model, budget)."""
    models, budgets, grouped = _group_interactive(records)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Summary of interactive performance across output-token budgets.}",
        "\\label{tab:interactive_budget_summary}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Model & $T_{\\max}$ & Success (\\%) & Comp. (\\%) & Cond. (\\%) & Fail (\\%) & Turns \\\\",
        "\\midrule",
    ]
    for m in models:
        escaped_m = m.replace("_", "\\_")
        for b in budgets:
            recs = grouped.get((m, b), [])
            if not recs:
                continue
            s = summarize_records(recs, pricing=pricing)
            lines.append(
                f"{escaped_m} & {b} & "
                f"{100.0 * s['end_to_end_success_rate']:.1f} & "
                f"{100.0 * s['completion_rate']:.1f} & "
                f"{100.0 * s['conditional_success_rate']:.1f} & "
                f"{100.0 * s['runtime_failure_rate']:.1f} & "
                f"{s['mean_operational_turns']:.2f} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def generate_all_artifacts(
    records: Sequence[RunRecord],
    output_dir: Path,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    pricing: Mapping[str, ModelPricing] = DEFAULT_PRICING,
) -> Dict[str, Path]:
    """Generate JSON report, LaTeX table, and publication figures into output_dir."""
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    report = compute_full_report(
        records, n_bootstrap=n_bootstrap, seed=seed, pricing=pricing
    )
    report_path = output_dir / "summary_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tex_path = output_dir / "summary_table.tex"
    tex_path.write_text(
        generate_latex_summary_table(records, pricing=pricing), encoding="utf-8"
    )

    artifacts = {
        "report_json": report_path,
        "summary_table_tex": tex_path,
        "fig_mean_success": plot_mean_success_by_budget(
            records, output_dir / "fig_mean_interactive_success.png"
        ),
        "fig_runtime_failure": plot_runtime_failure_by_budget(
            records, output_dir / "fig_mean_runtime_failure.png"
        ),
        "fig_cost_efficiency": plot_cost_efficiency(
            records, output_dir / "fig_cost_efficiency.png", pricing=pricing
        ),
    }
    return artifacts
