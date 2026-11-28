#!/usr/bin/env python3
"""Popularity-aware xQuAD re-ranking baseline.

As in popularity-aware xQuAD, the two aspects are the short-head and the
long-tail items, and each user's preference for them comes from the training
profile. Binary xQuAD rewards an aspect only while the list does not cover it,
and Smooth xQuAD lowers the reward as the share of the aspect in the list grows.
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

OUT_DIR = ROOT / "experiments/steering/xquad_baseline"

K = 10
CANDIDATE_K = 200
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
METHODS = ["binary_xquad", "smooth_xquad"]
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
REPORT_METRICS = [
    ("aplt_gain_pct_mean", "APLT gain (%)"),
    ("coverage_gain_pct_mean", "Coverage gain (%)"),
    ("arp_reduction_pct_mean", "ARP reduction (%)"),
    ("popreo_reduction_pct_mean", "PopREO reduction (%)"),
]
COLORS = {
    "binary_xquad": "#a855f7",
    "smooth_xquad": "#ec4899",
    "baseline": "#374151",
    "target": "#dc2626",
}
LINESTYLES = {
    "binary_xquad": "--",
    "smooth_xquad": "-",
}
LABELS = {
    "binary_xquad": "Binary xQuAD",
    "smooth_xquad": "Smooth xQuAD",
}
KEY_LAMBDAS = {0.2, 0.4, 0.6, 0.8, 1.0}


def seed_stat_label(n_seeds: int) -> str:
    return f"mean/std over {n_seeds} seeds" if n_seeds > 1 else "single seed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run popularity-aware xQuAD baseline on existing BPR artifacts."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--lambdas", nargs="+", type=float, default=LAMBDAS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate per-run xQuAD outputs even if summary.tsv exists.",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Only aggregate and plot existing per-run outputs.",
    )
    return parser.parse_args()


def build_category_membership(
    n_items: int, short_head: torch.Tensor, long_tail: torch.Tensor
) -> torch.Tensor:
    """Return item-category indicators ordered as [long_tail, short_head]."""
    membership = torch.zeros((n_items, 2), dtype=torch.float32)
    membership[long_tail, 0] = 1.0
    membership[short_head, 1] = 1.0
    return membership


def build_user_category_preferences(
    train: pd.DataFrame, n_users: int, item_categories: torch.Tensor
) -> torch.Tensor:
    """Estimate P(category | user) from each user's training profile."""
    prefs = torch.zeros((n_users, 2), dtype=torch.float32)
    user_indices = torch.as_tensor(train["uidx"].to_numpy(), dtype=torch.long)
    item_indices = torch.as_tensor(train["iidx"].to_numpy(), dtype=torch.long)
    prefs.index_add_(0, user_indices, item_categories[item_indices])
    totals = prefs.sum(dim=1, keepdim=True)
    fallback = torch.full_like(prefs, 0.5)
    return torch.where(totals > 0, prefs / totals.clamp(min=steering.EPS), fallback)


def xquad_coverage_factor(
    selected_counts: torch.Tensor, selected_len: int, method: str
) -> torch.Tensor:
    if selected_len == 0:
        return torch.ones(2, dtype=torch.float32)
    if method == "binary_xquad":
        return (selected_counts <= 0).float()
    if method == "smooth_xquad":
        covered_ratio = selected_counts / float(selected_len)
        return torch.pow(1.0 - covered_ratio, selected_len)
    raise ValueError(f"Unknown xQuAD method: {method}")


def xquad_select(
    candidate_scores: torch.Tensor,
    candidate_categories: torch.Tensor,
    user_category_preference: torch.Tensor,
    lambda_value: float,
    method: str,
    k: int,
) -> torch.Tensor:
    """Greedily select candidate positions with Binary or Smooth xQuAD."""
    n_candidates = candidate_scores.numel()
    if lambda_value <= steering.EPS:
        return torch.arange(min(k, n_candidates))

    relevance = normalize_relevance(candidate_scores, eps=steering.EPS)
    selected: list[int] = []
    selected_counts = torch.zeros(2, dtype=torch.float32)
    available = torch.ones(n_candidates, dtype=torch.bool)

    for step in range(min(k, n_candidates)):
        coverage_factor = xquad_coverage_factor(selected_counts, step, method)
        aspect_bonus = candidate_categories @ (
            user_category_preference * coverage_factor
        )
        xquad_scores = (1.0 - lambda_value) * relevance + lambda_value * aspect_bonus
        xquad_scores = xquad_scores.masked_fill(~available, -torch.inf)
        next_pos = int(torch.argmax(xquad_scores).item())
        selected.append(next_pos)
        selected_counts += candidate_categories[next_pos]
        available[next_pos] = False

    return torch.as_tensor(selected, dtype=torch.long)


def rerank_with_xquad(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    item_categories: torch.Tensor,
    user_category_preferences: torch.Tensor,
    train_mask: torch.Tensor,
    valid_user_indices: torch.Tensor,
    lambda_value: float,
    method: str,
    candidate_k: int,
) -> tuple[torch.Tensor, list[dict[str, int | float | str]]]:
    effective_candidate_k = min(candidate_k, item_embeddings.shape[0])
    topk_rows = []
    recommendation_rows: list[dict[str, int | float | str]] = []

    for user_idx in tqdm(
        valid_user_indices.tolist(),
        desc=f"{method} lambda={lambda_value:.2f}",
        leave=False,
    ):
        scores = user_embeddings[user_idx] @ item_embeddings.T
        scores = scores.masked_fill(train_mask[user_idx], -torch.inf)
        candidate_scores, candidates = torch.topk(scores, effective_candidate_k)
        candidate_categories = item_categories[candidates]
        selected_positions = xquad_select(
            candidate_scores=candidate_scores,
            candidate_categories=candidate_categories,
            user_category_preference=user_category_preferences[user_idx],
            lambda_value=float(lambda_value),
            method=method,
            k=K,
        )
        selected_items = candidates[selected_positions]
        topk_rows.append(selected_items)
        for rank, item_idx in enumerate(selected_items.tolist(), start=1):
            item_category = (
                "long_tail"
                if int(item_categories[item_idx, 0].item()) == 1
                else "short_head"
            )
            recommendation_rows.append(
                {
                    "internal_user_id": int(user_idx),
                    "internal_item_id": int(item_idx),
                    "rank": rank,
                    "method": method,
                    "lambda": lambda_value,
                    "candidate_k": effective_candidate_k,
                    "baseline_score": float(scores[item_idx]),
                    "item_category": item_category,
                }
            )

    return torch.stack(topk_rows), recommendation_rows


def evaluate_run(
    run: dict[str, object],
    out_dir: Path,
    lambdas: list[float],
    methods: list[str],
    candidate_k: int,
    force: bool,
    skip: bool,
) -> None:
    run_out = out_dir / "runs" / str(run["run_id"])
    summary_path = run_out / "summary.tsv"
    if skip or (summary_path.exists() and not force):
        print(f"Skipping existing xQuAD output for {run['run_id']}", flush=True)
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
    item_categories = build_category_membership(n_items, short_head, long_tail)
    user_category_preferences = build_user_category_preferences(
        train, n_users, item_categories
    )

    baseline_scores = user_embeddings[valid_user_indices] @ item_embeddings.T
    baseline_scores[train_mask[valid_user_indices]] = -torch.inf
    baseline_topk = torch.topk(baseline_scores, K, dim=1).indices
    baseline_metrics = steering.evaluate_topk(
        baseline_topk, target, item_counts, short_head, long_tail, n_users, n_items
    )

    results = []
    recommendations = []
    for method in methods:
        for lambda_value in lambdas:
            topk_indices, rec_rows = rerank_with_xquad(
                user_embeddings=user_embeddings,
                item_embeddings=item_embeddings,
                item_categories=item_categories,
                user_category_preferences=user_category_preferences,
                train_mask=train_mask,
                valid_user_indices=valid_user_indices,
                lambda_value=float(lambda_value),
                method=method,
                candidate_k=candidate_k,
            )
            metrics = steering.evaluate_topk(
                topk_indices,
                target,
                item_counts,
                short_head,
                long_tail,
                n_users,
                n_items,
            )
            row: dict[str, int | float | str] = {
                "dataset": run["dataset"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "method": method,
                "lambda": float(lambda_value),
                "popularity_bias_weight": float(lambda_value),
                "relevance_weight": 1.0 - float(lambda_value),
                "candidate_k": min(candidate_k, n_items),
                "aspects": "long_tail,short_head",
                "category_order": "long_tail,short_head",
                "relevance": "BPR dot-product score, min-max normalized per user candidate set",
                "user_aspect_prior": "training-profile proportion per popularity category",
                "n_users": n_users,
                "n_items": n_items,
                "n_valid_users": int(valid_user_indices.numel()),
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                "mean_user_long_tail_prior": float(
                    user_category_preferences[:, 0].mean().item()
                ),
                "mean_user_short_head_prior": float(
                    user_category_preferences[:, 1].mean().item()
                ),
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
        "purpose": "Popularity-aware xQuAD post-hoc re-ranking baseline following Abdollahpouri et al.",
        "formula": "score(v) = (1-lambda)P(v|u) + lambda * sum_c P(c|u)P(v|c)prod_{i in S}(1-P(i|c,S))",
        "dataset": run["dataset"],
        "seed": run["seed"],
        "run_id": run["run_id"],
        "checkpoint_path": str(checkpoint_path),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "top_k": K,
        "candidate_k": min(candidate_k, n_items),
        "lambdas": lambdas,
        "methods": methods,
        "aspects": ["long_tail", "short_head"],
        "pop_ratio": steering.POP_RATIO,
        "n_short_head": int(short_head.numel()),
        "n_long_tail": int(long_tail.numel()),
        "note": "lambda=0 ignores the xQuAD aspect bonus and should reproduce the BPR top-k baseline exactly.",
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

    baseline = aggregate[
        aggregate["lambda"].eq(0.0) & aggregate["method"].eq("smooth_xquad")
    ].copy()
    baseline["method"] = "BPR baseline"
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
        group_df[group_df["method"].isin(METHODS)]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("lambda")
    )
    n_seeds = int(group_df["n_seeds"].max())
    stat = seed_stat_label(n_seeds)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    fig.suptitle(
        f"{key.dataset} - xQuAD {y_label}", fontsize=17, fontweight="bold", y=0.98
    )
    fig.text(
        0.5,
        0.935,
        f"{key.split}, ratio={key.ratio:g}; {stat}.",
        ha="center",
        fontsize=10.5,
        color="#6b7280",
    )
    configure_axis(ax, y_label)

    for method in METHODS:
        method_data = data[data["method"].eq(method)].sort_values("lambda")
        if method_data.empty:
            continue
        ax.plot(
            method_data["ndcg_loss_pct_mean"],
            method_data[y_col],
            marker="o",
            markersize=5.2,
            linewidth=2.4,
            color=COLORS[method],
            linestyle=LINESTYLES[method],
            label=LABELS[method],
        )
        for _, row in method_data.iterrows():
            x = float(row["ndcg_loss_pct_mean"])
            y = float(row[y_col])
            lam = round(float(row["lambda"]), 1)
            if lam not in KEY_LAMBDAS or not (1.0 <= x <= X_AXIS_VIEW[1]):
                continue
            ax.annotate(
                f"lambda={lam:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(7, 7 if method == "smooth_xquad" else -14),
                fontsize=8.5,
                color=COLORS[method],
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
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path = figures_dir / f"{key.slug}_{suffix}.png"
    fig.savefig(path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_report_summary(
    key: GroupKey, group_df: pd.DataFrame, figures_dir: Path
) -> Path | None:
    """Create a compact report figure for Binary vs Smooth xQuAD."""
    data = (
        group_df[group_df["method"].isin(METHODS)]
        .dropna(subset=["ndcg_loss_pct_mean"])
        .sort_values("lambda")
    )
    if data.empty:
        return None

    n_seeds = int(group_df["n_seeds"].max())
    stat = seed_stat_label(n_seeds)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        f"{key.dataset} - Binary vs Smooth xQuAD",
        fontsize=22,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        f"{key.split}, ratio={key.ratio:g}; {stat}.",
        ha="center",
        fontsize=11.5,
        color="#6b7280",
    )

    legend_handles = []
    legend_labels = []
    for ax, (y_col, y_label) in zip(axes.flat, REPORT_METRICS):
        metric_data = data.dropna(subset=[y_col])
        configure_axis(ax, y_label)
        ax.set_title(y_label, fontsize=14.5, fontweight="bold", pad=10)

        for method in METHODS:
            method_data = metric_data[metric_data["method"].eq(method)].sort_values(
                "lambda"
            )
            if method_data.empty:
                continue
            (line,) = ax.plot(
                method_data["ndcg_loss_pct_mean"],
                method_data[y_col],
                marker="o",
                markersize=4.8,
                linewidth=2.3,
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                label=LABELS[method],
            )
            if LABELS[method] not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(LABELS[method])

            for _, row in method_data.iterrows():
                x = float(row["ndcg_loss_pct_mean"])
                y = float(row[y_col])
                lam = round(float(row["lambda"]), 1)
                should_label = (method == "smooth_xquad" and lam in {0.7, 1.0}) or (
                    method == "binary_xquad" and lam == 1.0
                )
                if not should_label or not (1.0 <= x <= X_AXIS_VIEW[1]):
                    continue
                if method == "smooth_xquad" and lam == 0.7:
                    xytext = (7, 10)
                elif method == "smooth_xquad":
                    xytext = (8, 6)
                else:
                    xytext = (8, -16)
                ax.annotate(
                    f"lambda={lam:.1f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=xytext,
                    fontsize=8,
                    color=COLORS[method],
                    weight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.78,
                    },
                )

        limits = visible_y_limits(metric_data, y_col)
        if limits is not None:
            ax.set_ylim(*limits)

    target_handle = plt.Line2D(
        [],
        [],
        color=COLORS["target"],
        linestyle="--",
        linewidth=1.5,
        label="5% nDCG loss target",
    )
    baseline_handle = plt.Line2D(
        [],
        [],
        color=COLORS["baseline"],
        marker="o",
        linestyle="None",
        markersize=8,
        label="BPR baseline",
    )
    fig.legend(
        [target_handle, baseline_handle, *legend_handles],
        ["5% nDCG loss target", "BPR baseline", *legend_labels],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=4,
        fontsize=10,
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path = figures_dir / f"{key.slug}_xquad_four_metric_summary.png"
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
        group_df[group_df["method"].isin(METHODS)]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("lambda")
    )
    n_seeds = int(group_df["n_seeds"].max())
    stat = seed_stat_label(n_seeds)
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
    for method in METHODS:
        method_data = data[data["method"].eq(method)].sort_values("lambda")
        if method_data.empty:
            continue
        dash = "dash" if LINESTYLES[method] == "--" else "solid"
        fig.add_trace(
            go.Scatter(
                x=method_data["ndcg_loss_pct_mean"],
                y=method_data[y_col],
                mode="lines+markers",
                name=LABELS[method],
                customdata=list(
                    zip(
                        method_data["lambda"].map(lambda value: f"{value:.2f}"),
                        method_data["n_seeds"],
                    )
                ),
                hovertemplate=f"<b>{LABELS[method]}</b><br>lambda: %{{customdata[0]}}<br>nDCG loss: %{{x:.3f}}%<br>{y_label}: %{{y:.3f}}%<br>n seeds: %{{customdata[1]}}<extra></extra>",
                line={"color": COLORS[method], "width": 2.6, "dash": dash},
                marker={"color": COLORS[method], "size": 8},
            )
        )
    fig.update_layout(
        title={
            "text": f"{key.dataset} - xQuAD {y_label}<br><sup>{key.split}, ratio={key.ratio:g}; {stat}. Zoom/pan enabled.</sup>",
            "x": 0.5,
            "xanchor": "center",
        },
        template="plotly_white",
        width=1100,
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
        if (
            key.dataset == "movielens_1m"
            and key.split == "random_holdout"
            and abs(key.ratio - 0.1) < 1e-9
        ):
            summary_path = plot_report_summary(key, group_df, figures_dir)
            if summary_path is not None:
                produced.append(summary_path)
    (figures_dir / "FIGURES.md").write_text(
        "# xQuAD baseline figures\n\n"
        "Generated with matplotlib/seaborn. The PNG files are the official static figures.\n\n"
        "The x-axis view is fixed to `[-5, 25]` nDCG loss percentage points with ticks at `0, 5, 10, 15, 20`.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(produced)),
        encoding="utf-8",
    )
    (interactive_dir / "README.md").write_text(
        "# Interactive xQuAD baseline figures\n\n"
        "These browser-explorable figures mirror the PNG plots in `../figures/` and are generated with Plotly.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(interactive)),
        encoding="utf-8",
    )


def validate_sanity(out_dir: Path) -> None:
    relative_metrics = [
        "ndcg_loss_pct",
        "recall_loss_pct",
        "aplt_gain_pct",
        "arp_reduction_pct",
        "coverage_gain_pct",
        "gini_reduction_pct",
        "popreo_reduction_pct",
    ]
    for run in RUNS:
        summary = pd.read_csv(
            out_dir / "runs" / str(run["run_id"]) / "summary.tsv", sep="\t"
        )
        for method in METHODS:
            row = summary[summary["method"].eq(method) & summary["lambda"].eq(0.0)]
            if row.empty:
                raise AssertionError(
                    f"Missing lambda=0 row for {run['run_id']} {method}"
                )
            row = row.iloc[0]
            for metric in relative_metrics:
                if abs(float(row[metric])) > 1e-9:
                    raise AssertionError(
                        f"xQuAD lambda=0 sanity failed on {run['run_id']} {method} {metric}: {row[metric]}"
                    )
        present = set(summary["method"].unique())
        missing = set(METHODS) - present
        if missing:
            raise AssertionError(
                f"Missing xQuAD methods for {run['run_id']}: {sorted(missing)}"
            )


def write_selected_configurations(out_dir: Path, aggregate: pd.DataFrame) -> None:
    xquad = aggregate[aggregate["method"].isin(METHODS)].copy()
    rows = []
    for (dataset, split, ratio, method), group in xquad.groupby(
        ["dataset", "test_splitting_strategy", "test_splitting_ratio", "method"],
        dropna=False,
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
    pd.DataFrame(rows).to_csv(
        out_dir / "selected_configurations.tsv", sep="\t", index=False
    )


def write_readme(
    out_dir: Path, lambdas: list[float], methods: list[str], candidate_k: int
) -> None:
    (out_dir / "README.md").write_text(
        "# xQuAD popularity-aware baseline\n\n"
        "This experiment implements Binary xQuAD and Smooth xQuAD as separate post-hoc re-ranking baselines. "
        "It follows the popularity-bias adaptation from Abdollahpouri et al., using short-head and long-tail as the explicit aspects.\n\n"
        "Formula:\n\n"
        "```text\n"
        "score(v) = (1 - lambda) * P(v | u) + lambda * sum_c P(c | u) P(v | c) prod_{i in S}(1 - P(i | c, S))\n"
        "```\n\n"
        "Definitions:\n\n"
        "- `P(v | u)` is the BPR dot-product score min-max normalized in the user candidate set.\n"
        "- `P(v | c)` is a binary item-category indicator.\n"
        "- `P(c | u)` is estimated from the user's training profile as the category proportion.\n"
        "- Categories are `long_tail` and `short_head`, using the same `POP_RATIO=0.8` split as steering.\n"
        "- `binary_xquad` treats a category as covered once an item from that category is selected.\n"
        "- `smooth_xquad` uses progressive category coverage from the partial list.\n"
        "- `lambda=0` ignores the xQuAD bonus and reproduces BPR.\n\n"
        f"Configuration: `top_k={K}`, `candidate_k={candidate_k}`, `lambdas={lambdas}`, `methods={methods}`.\n\n"
        "Outputs:\n\n"
        "- `runs/*/results.tsv` and `runs/*/summary.tsv`: per-run xQuAD metrics.\n"
        "- `aggregate_results.tsv` and `aggregate_summary.tsv`: aggregate tables by dataset/split/method/lambda.\n"
        "- `selected_configurations.tsv`: best xQuAD points within the `5%` nDCG-loss budget and strongest stress-test points.\n"
        "- `figures/`: official PNG figures.\n"
        "- `interactive/`: Plotly HTML files for local exploration.\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(value) for value in args.lambdas]
    methods = list(args.methods)
    for run in RUNS:
        evaluate_run(
            run,
            args.out_dir,
            lambdas,
            methods,
            args.candidate_k,
            args.force,
            args.skip_rerank,
        )
    aggregate = collect_results(args.out_dir)
    validate_sanity(args.out_dir)
    write_selected_configurations(args.out_dir, aggregate)
    write_plots(args.out_dir, aggregate)
    write_readme(args.out_dir, lambdas, methods, args.candidate_k)
    print(f"Wrote xQuAD baseline to {args.out_dir}")


if __name__ == "__main__":
    main()
