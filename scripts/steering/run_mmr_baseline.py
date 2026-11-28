#!/usr/bin/env python3
"""MMR re-ranking baseline on the BPR checkpoints used for steering.

MMR reorders the top candidates of the unchanged model and trades relevance
against the similarity to the items already selected. It changes no embedding,
so it shows what a standard re-ranking achieves without steering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import torch
from plotly.subplots import make_subplots
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.plots import plot_steering_comparison as base_plots  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    GroupKey,
    RANDOM_HOLDOUT_RUNS,
    ROOT,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_interactive_figures,
    cleanup_static_figures,
    normalize_relevance,
    remove_legacy_dashboards,
    run_paths,
    visible_y_limits,
)

OUT_DIR = ROOT / "experiments/steering/mmr_baseline"

K = 10
CANDIDATE_K = 200
LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
RUNS = RANDOM_HOLDOUT_RUNS

METRICS = [
    "nDCG",
    "Recall",
    "APLT",
    "ARP",
    "ItemCoverage",
    "ShannonEntropy",
    "Gini",
    "PopREO",
    "ndcg_loss_pct",
    "aplt_gain_pct",
    "arp_reduction_pct",
    "coverage_gain_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
]
PLOT_METRICS = [
    ("aplt_gain_pct_mean", "APLT gain (%)", "aplt_gain_pct"),
    ("coverage_gain_pct_mean", "Coverage gain (%)", "coverage_gain_pct"),
    ("arp_reduction_pct_mean", "ARP reduction (%)", "arp_reduction_pct"),
    ("gini_reduction_pct_mean", "Gini reduction (%)", "gini_reduction_pct"),
    ("popreo_reduction_pct_mean", "PopREO reduction (%)", "popreo_reduction_pct"),
]
COLORS = {
    "mmr": "#f97316",
    "baseline": "#374151",
    "target": "#dc2626",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MMR re-ranking baseline on existing BPR artifacts."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--lambdas", nargs="+", type=float, default=LAMBDAS)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate per-run MMR outputs even if summary.tsv exists.",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Only aggregate and plot existing per-run outputs.",
    )
    return parser.parse_args()


def mmr_select(
    candidate_scores: torch.Tensor,
    candidate_similarity: torch.Tensor,
    lambda_value: float,
    k: int,
) -> torch.Tensor:
    """Select candidate positions using maximal marginal relevance."""
    n_candidates = candidate_scores.numel()
    if n_candidates <= k and lambda_value >= 1.0 - steering.EPS:
        return torch.arange(n_candidates)

    relevance = normalize_relevance(candidate_scores, eps=steering.EPS)
    selected: list[int] = []
    available = torch.ones(n_candidates, dtype=torch.bool)

    for step in range(min(k, n_candidates)):
        if step == 0:
            mmr_scores = relevance.clone()
        else:
            selected_tensor = torch.as_tensor(selected, dtype=torch.long)
            max_similarity = candidate_similarity[:, selected_tensor].max(dim=1).values
            mmr_scores = (
                lambda_value * relevance - (1.0 - lambda_value) * max_similarity
            )
        mmr_scores = mmr_scores.masked_fill(~available, -torch.inf)
        next_pos = int(torch.argmax(mmr_scores).item())
        selected.append(next_pos)
        available[next_pos] = False

    return torch.as_tensor(selected, dtype=torch.long)


def rerank_with_mmr(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    train_mask: torch.Tensor,
    valid_user_indices: torch.Tensor,
    lambda_value: float,
    candidate_k: int,
) -> tuple[torch.Tensor, list[dict[str, int | float]]]:
    item_norm = steering.normalize_rows(item_embeddings.float())
    effective_candidate_k = min(candidate_k, item_embeddings.shape[0])
    topk_rows = []
    recommendation_rows: list[dict[str, int | float]] = []

    for raw_rank, user_idx in enumerate(
        tqdm(
            valid_user_indices.tolist(),
            desc=f"MMR lambda={lambda_value:.2f}",
            leave=False,
        )
    ):
        scores = user_embeddings[user_idx] @ item_embeddings.T
        scores = scores.masked_fill(train_mask[user_idx], -torch.inf)
        candidate_scores, candidates = torch.topk(scores, effective_candidate_k)

        if lambda_value >= 1.0 - steering.EPS:
            selected_positions = torch.arange(K)
        else:
            candidate_vectors = item_norm[candidates]
            candidate_similarity = candidate_vectors @ candidate_vectors.T
            selected_positions = mmr_select(
                candidate_scores, candidate_similarity, lambda_value, K
            )

        selected_items = candidates[selected_positions]
        topk_rows.append(selected_items)
        for rank, item_idx in enumerate(selected_items.tolist(), start=1):
            recommendation_rows.append(
                {
                    "internal_user_id": int(user_idx),
                    "internal_item_id": int(item_idx),
                    "rank": rank,
                    "lambda": lambda_value,
                    "candidate_k": effective_candidate_k,
                    "baseline_score": float(scores[item_idx]),
                }
            )

    return torch.stack(topk_rows), recommendation_rows


def evaluate_run(
    run: dict[str, object],
    out_dir: Path,
    lambdas: list[float],
    candidate_k: int,
    force: bool,
    skip: bool,
) -> None:
    run_out = out_dir / "runs" / str(run["run_id"])
    summary_path = run_out / "summary.tsv"
    if skip or (summary_path.exists() and not force):
        print(f"Skipping existing MMR output for {run['run_id']}", flush=True)
        return

    checkpoint_path, train_path, test_path = run_paths(run)
    for path in [checkpoint_path, train_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    run_out.mkdir(parents=True, exist_ok=True)
    train, test, raw_users, raw_items = steering.load_split(train_path, test_path)
    n_users = len(raw_users)
    n_items = len(raw_items)
    train_mask, target, item_counts = steering.build_eval_tensors(
        train, test, n_users, n_items
    )
    valid_user_indices = torch.where((target > 0).any(dim=1))[0]

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    user_embeddings = state_dict["user_embedding.weight"].float()
    item_embeddings = state_dict["item_embedding.weight"][:-1].float()
    short_head, long_tail = steering.compute_head_tail(item_counts, steering.POP_RATIO)

    baseline_scores = user_embeddings[valid_user_indices] @ item_embeddings.T
    baseline_scores[train_mask[valid_user_indices]] = -torch.inf
    baseline_topk = torch.topk(baseline_scores, K, dim=1).indices
    baseline_metrics = steering.evaluate_topk(
        baseline_topk, target, item_counts, short_head, long_tail, n_users, n_items
    )

    results = []
    recommendations = []
    for lambda_value in lambdas:
        topk_indices, rec_rows = rerank_with_mmr(
            user_embeddings=user_embeddings,
            item_embeddings=item_embeddings,
            train_mask=train_mask,
            valid_user_indices=valid_user_indices,
            lambda_value=float(lambda_value),
            candidate_k=candidate_k,
        )
        metrics = steering.evaluate_topk(
            topk_indices, target, item_counts, short_head, long_tail, n_users, n_items
        )
        row: dict[str, int | float | str] = {
            "dataset": run["dataset"],
            "seed": run["seed"],
            "run_id": run["run_id"],
            "method": "MMR",
            "lambda": float(lambda_value),
            "diversity_weight": 1.0 - float(lambda_value),
            "candidate_k": min(candidate_k, n_items),
            "similarity": "cosine_item_embedding",
            "relevance": "BPR dot-product score, min-max normalized per user candidate set",
            "n_users": n_users,
            "n_items": n_items,
            "n_valid_users": int(valid_user_indices.numel()),
            "n_short_head": int(short_head.numel()),
            "n_long_tail": int(long_tail.numel()),
        }
        row.update(metrics)
        results.append(row)
        recommendations.extend(rec_rows)

    results_df = pd.DataFrame(results)
    summary_df = steering.add_relative_summary(results_df, pd.Series(baseline_metrics))
    results_df.to_csv(run_out / "results.tsv", sep="\t", index=False)
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame(recommendations).to_csv(
        run_out / "recommendations.tsv", sep="\t", index=False
    )
    metadata = {
        "purpose": "MMR post-hoc re-ranking baseline for comparing steering against a classic diversity method.",
        "formula": "argmax_i lambda * rel(u,i) - (1-lambda) * max_{j in S} sim(i,j)",
        "dataset": run["dataset"],
        "seed": run["seed"],
        "run_id": run["run_id"],
        "checkpoint_path": str(checkpoint_path),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "top_k": K,
        "candidate_k": min(candidate_k, n_items),
        "lambdas": lambdas,
        "similarity": "cosine over BPR item embeddings",
        "relevance": "BPR dot-product score min-max normalized within the user candidate set",
        "note": "lambda=1 should reproduce the BPR top-k baseline exactly because diversity is ignored.",
    }
    (run_out / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def collect_results(out_dir: Path) -> pd.DataFrame:
    frames = []
    for run in RUNS:
        summary_path = out_dir / "runs" / str(run["run_id"]) / "summary.tsv"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summary = pd.read_csv(summary_path, sep="\t")
        summary["dataset"] = run["dataset"]
        summary["seed"] = run["seed"]
        summary["run_id"] = run["run_id"]
        summary["test_splitting_strategy"] = run["split"]
        summary["test_splitting_ratio"] = run["ratio"]
        frames.append(summary)
    results = pd.concat(frames, ignore_index=True, sort=False)

    group_cols = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "lambda",
        "diversity_weight",
        "candidate_k",
    ]
    agg_spec = {
        metric: ["mean", "std"] for metric in METRICS if metric in results.columns
    }
    grouped = results.groupby(group_cols, dropna=False)
    aggregate = grouped.agg(agg_spec)
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    seed_counts = grouped["seed"].nunique().reset_index(name="n_seeds")
    aggregate = aggregate.merge(seed_counts, on=group_cols, how="left")

    baseline = aggregate[aggregate["lambda"].eq(1.0)].copy()
    baseline["method"] = "BPR baseline"
    baseline["diversity_weight"] = 0.0
    aggregate = pd.concat([aggregate, baseline], ignore_index=True, sort=False)

    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    aggregate.to_csv(out_dir / "aggregate_summary.tsv", sep="\t", index=False)
    return aggregate


def configure_axis(ax: plt.Axes, y_label: str) -> None:
    ax.axvline(
        5,
        color=COLORS["target"],
        linestyle="--",
        linewidth=1.5,
        label="5% nDCG loss target",
    )
    ax.axhline(0, color="#9ca3af", linewidth=1.0, alpha=0.8)
    ax.scatter([0], [0], color=COLORS["baseline"], s=62, zorder=5, label="BPR baseline")
    ax.annotate(
        "BPR baseline",
        (0, 0),
        textcoords="offset points",
        xytext=(8, -16),
        fontsize=9,
        weight="bold",
        color=COLORS["baseline"],
    )
    ax.set_xlabel("nDCG@10 loss (%)")
    ax.set_ylabel(y_label)
    ax.set_xlim(*X_AXIS_VIEW)
    ax.set_xticks(X_AXIS_TICKS)
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)


def plot_metric(
    key: GroupKey,
    group_df: pd.DataFrame,
    y_col: str,
    y_label: str,
    suffix: str,
    figures_dir: Path,
) -> Path:
    data = (
        group_df[group_df["method"].eq("MMR")]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("diversity_weight")
    )
    n_seeds = int(group_df["n_seeds"].max())
    stat = (
        f"mean/std over {n_seeds} seeds"
        if n_seeds > 1
        else "single seed, no std claimed"
    )
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    ax.set_title(f"{key.dataset}: MMR - {y_label}", fontsize=17, fontweight="bold")
    ax.text(
        0.5,
        1.02,
        f"{key.split}, ratio={key.ratio:g}; {stat}. x-axis uses nDCG loss from BPR baseline.",
        transform=ax.transAxes,
        ha="center",
        fontsize=10.5,
        color="#6b7280",
    )
    configure_axis(ax, y_label)
    ax.plot(
        data["ndcg_loss_pct_mean"],
        data[y_col],
        marker="o",
        markersize=5.5,
        linewidth=2.4,
        color=COLORS["mmr"],
        label="MMR",
    )
    for _, row in data.iterrows():
        x = float(row["ndcg_loss_pct_mean"])
        y = float(row[y_col])
        if not (1.0 <= x <= X_AXIS_VIEW[1]):
            continue
        diversity = float(row["diversity_weight"])
        if diversity not in {0.2, 0.4, 0.6, 0.8, 1.0}:
            continue
        ax.annotate(
            f"d={diversity:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(7, 7),
            fontsize=8.5,
            color=COLORS["mmr"],
            weight="bold",
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
            },
        )
    limits = visible_y_limits(data, y_col)
    if limits is not None:
        ax.set_ylim(*limits)
    ax.legend(loc="best", fontsize=9, frameon=True)
    fig.tight_layout()
    path = figures_dir / f"{key.slug}_{suffix}.png"
    fig.savefig(path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_interactive_metric(
    key: GroupKey,
    group_df: pd.DataFrame,
    y_col: str,
    y_label: str,
    suffix: str,
    interactive_dir: Path,
) -> Path:
    data = (
        group_df[group_df["method"].eq("MMR")]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("diversity_weight")
    )
    n_seeds = int(group_df["n_seeds"].max())
    stat = (
        f"mean/std over {n_seeds} seeds"
        if n_seeds > 1
        else "single seed, no std claimed"
    )
    fig = make_subplots(rows=1, cols=1)
    fig.add_vline(x=5, line={"color": COLORS["target"], "width": 1.5, "dash": "dash"})
    fig.add_hline(y=0, line={"color": "#9ca3af", "width": 1.0})
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            name="BPR baseline",
            marker={"color": COLORS["baseline"], "size": 11},
            hovertemplate="<b>BPR baseline</b><br>nDCG loss: 0.000%<br>"
            + f"{y_label}: 0.000%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["ndcg_loss_pct_mean"],
            y=data[y_col],
            mode="lines+markers",
            name="MMR",
            customdata=list(
                zip(
                    data["lambda"].map(lambda value: f"{value:.2f}"),
                    data["diversity_weight"].map(lambda value: f"{value:.2f}"),
                    data["n_seeds"],
                )
            ),
            hovertemplate="<b>MMR</b><br>lambda: %{customdata[0]}<br>diversity weight: %{customdata[1]}<br>nDCG loss: %{x:.3f}%<br>"
            + f"{y_label}: "
            + "%{y:.3f}%<br>n seeds: %{customdata[2]}<extra></extra>",
            line={"color": COLORS["mmr"], "width": 2.6},
            marker={"color": COLORS["mmr"], "size": 8},
        )
    )
    fig.update_layout(
        title={
            "text": f"{key.dataset}: MMR - {y_label}<br><sup>{key.split}, ratio={key.ratio:g}; {stat}. Zoom/pan enabled.</sup>",
            "x": 0.5,
            "xanchor": "center",
        },
        template="plotly_white",
        width=1050,
        height=650,
        legend={"orientation": "h", "y": 1.08, "x": 0.5, "xanchor": "center"},
        margin={"l": 70, "r": 40, "t": 120, "b": 70},
    )
    fig.update_xaxes(
        title_text="nDCG@10 loss (%)",
        range=list(X_AXIS_VIEW),
        tickvals=X_AXIS_TICKS,
        showgrid=True,
        gridcolor="#e5e7eb",
    )
    y_limits = visible_y_limits(data, y_col)
    if y_limits is None:
        fig.update_yaxes(title_text=y_label, showgrid=True, gridcolor="#e5e7eb")
    else:
        fig.update_yaxes(
            title_text=y_label, range=list(y_limits), showgrid=True, gridcolor="#e5e7eb"
        )
    path = interactive_dir / f"{key.slug}_{suffix}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path


def write_plots(out_dir: Path, aggregate: pd.DataFrame) -> None:
    base_plots.configure_matplotlib()
    sns.set_theme(style="whitegrid")
    remove_legacy_dashboards(out_dir)
    figures_dir = cleanup_static_figures(out_dir)
    interactive_dir = cleanup_interactive_figures(out_dir)
    produced = []
    interactive = []
    group_cols = ["dataset", "test_splitting_strategy", "test_splitting_ratio"]
    for values, group_df in aggregate.groupby(group_cols, dropna=False):
        key = GroupKey(str(values[0]), str(values[1]), float(values[2]))
        for y_col, y_label, suffix in PLOT_METRICS:
            produced.append(
                plot_metric(key, group_df, y_col, y_label, suffix, figures_dir)
            )
            interactive.append(
                plot_interactive_metric(
                    key, group_df, y_col, y_label, suffix, interactive_dir
                )
            )
    (figures_dir / "FIGURES.md").write_text(
        "# MMR baseline figures\n\n"
        "Generated with matplotlib/seaborn. The PNG files are the official static figures.\n\n"
        "The x-axis view is fixed to `[-5, 25]` nDCG loss percentage points with ticks at `0, 5, 10, 15, 20`.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(produced)),
        encoding="utf-8",
    )
    (interactive_dir / "README.md").write_text(
        "# Interactive MMR baseline figures\n\n"
        "These browser-explorable figures mirror the PNG plots in `../figures/` and are generated with Plotly.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(interactive)),
        encoding="utf-8",
    )


def validate_sanity(out_dir: Path) -> None:
    for run in RUNS:
        summary = pd.read_csv(
            out_dir / "runs" / str(run["run_id"]) / "summary.tsv", sep="\t"
        )
        baseline = summary[summary["lambda"].eq(1.0)].iloc[0]
        relative_metrics = [
            "ndcg_loss_pct",
            "recall_loss_pct",
            "aplt_gain_pct",
            "arp_reduction_pct",
            "coverage_gain_pct",
            "gini_reduction_pct",
            "popreo_reduction_pct",
        ]
        for metric in relative_metrics:
            if abs(float(baseline[metric])) > 1e-9:
                raise AssertionError(
                    f"MMR lambda=1 sanity failed on {run['run_id']} {metric}: {baseline[metric]}"
                )


def write_selected_configurations(out_dir: Path, aggregate: pd.DataFrame) -> None:
    mmr = aggregate[aggregate["method"].eq("MMR")].copy()
    rows = []
    for (dataset, split, ratio), group in mmr.groupby(
        ["dataset", "test_splitting_strategy", "test_splitting_ratio"], dropna=False
    ):
        within_budget = group[group["ndcg_loss_pct_mean"].le(5.0)]
        if not within_budget.empty:
            best = (
                within_budget.sort_values(
                    ["aplt_gain_pct_mean", "coverage_gain_pct_mean"], ascending=False
                )
                .iloc[0]
                .copy()
            )
            best["selection_reason"] = "best APLT gain with nDCG loss <= 5%"
            rows.append(best)
        strongest = (
            group.sort_values(
                ["aplt_gain_pct_mean", "coverage_gain_pct_mean"], ascending=False
            )
            .iloc[0]
            .copy()
        )
        strongest["selection_reason"] = "strongest APLT gain regardless of nDCG loss"
        rows.append(strongest)
    selected = pd.DataFrame(rows)
    selected.to_csv(out_dir / "selected_configurations.tsv", sep="\t", index=False)


def write_readme(out_dir: Path, lambdas: list[float], candidate_k: int) -> None:
    (out_dir / "README.md").write_text(
        "# MMR re-ranking baseline\n\n"
        "This experiment adds Maximal Marginal Relevance (MMR) as a classic post-hoc re-ranking baseline. "
        "It reuses the existing BPR checkpoints/splits and performs no retraining.\n\n"
        "MMR builds the final top-k list one item at a time. At each step, it selects the candidate with the best trade-off between BPR relevance and dissimilarity from already selected items.\n\n"
        "Formula:\n\n"
        "```text\n"
        "MMR(i | u, S) = lambda * rel(u, i) - (1 - lambda) * max_{j in S} sim(i, j)\n"
        "```\n\n"
        "Where:\n\n"
        "- `S` is the partial recommendation list already selected.\n"
        "- `rel(u, i)` is the BPR dot-product score, min-max normalized within the candidate set for user `u`.\n"
        "- `sim(i, j)` is cosine similarity between BPR item embeddings.\n"
        "- `lambda=1` ignores diversity and should reproduce the BPR baseline.\n"
        "- lower `lambda` increases the diversity penalty.\n\n"
        f"Configuration: `top_k={K}`, `candidate_k={candidate_k}`, `lambdas={lambdas}`.\n\n"
        "Outputs:\n\n"
        "- `runs/*/results.tsv` and `runs/*/summary.tsv`: per-run MMR metrics.\n"
        "- `aggregate_results.tsv` and `aggregate_summary.tsv`: aggregate tables by dataset/split/lambda.\n"
        "- `selected_configurations.tsv`: best MMR points within the `5%` nDCG-loss budget and strongest stress-test points.\n"
        "- `figures/`: official PNG figures.\n"
        "- `interactive/`: Plotly HTML files for local exploration.\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(value) for value in args.lambdas]
    for run in RUNS:
        evaluate_run(
            run, args.out_dir, lambdas, args.candidate_k, args.force, args.skip_rerank
        )
    aggregate = collect_results(args.out_dir)
    validate_sanity(args.out_dir)
    write_selected_configurations(args.out_dir, aggregate)
    write_plots(args.out_dir, aggregate)
    write_readme(args.out_dir, lambdas, args.candidate_k)
    print(f"Wrote MMR baseline to {args.out_dir}")


if __name__ == "__main__":
    main()
