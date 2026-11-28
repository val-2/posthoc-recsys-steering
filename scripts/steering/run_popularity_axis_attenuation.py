#!/usr/bin/env python3
"""Attenuate the score component carried by an empirical popularity axis.

The experiment keeps BPR fixed and transforms every item embedding as

    q_i' = q_i - lambda * (q_i^T b - mean_j(q_j^T b)) * b

where b is the normalized head-minus-tail direction estimated from normalized
item embeddings.  The exact variant scales centered coordinates on b by
1-lambda; a second control restores every item's original norm afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.steering import run_direction_group_ablation as ablation  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    RANDOM_HOLDOUT_RUNS,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_static_figures,
    run_paths,
    visible_y_limits,
)

OUT_DIR = ROOT / "experiments/steering/popularity_axis_attenuation"
COMPARATOR_PATH = (
    ROOT / "experiments/steering/normalization_controls/aggregate_summary.tsv"
)
LAMBDAS = tuple(round(value * 0.05, 2) for value in range(21))
METHODS = ("axis_attenuation_exact", "axis_attenuation_norm_preserve")
PLOT_DATASET = "movielens_1m"
RAW_METRICS = (
    "nDCG",
    "Recall",
    "APLT",
    "ARP",
    "ItemCoverage",
    "ShannonEntropy",
    "Gini",
    "PopREO",
)
RELATIVE_METRICS = (
    "ndcg_loss_pct",
    "recall_loss_pct",
    "aplt_gain_pct",
    "arp_reduction_pct",
    "coverage_gain_pct",
    "entropy_gain_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
)
PLOT_METRICS = (
    ("aplt_gain_pct", "APLT gain (%)", "aplt_gain"),
    ("coverage_gain_pct", "Coverage gain (%)", "coverage_gain"),
    ("arp_reduction_pct", "ARP reduction (%)", "arp_reduction"),
    ("gini_reduction_pct", "Gini reduction (%)", "gini_reduction"),
    ("popreo_reduction_pct", "PopREO reduction (%)", "popreo_reduction"),
)
COLORS = {
    "axis_attenuation_exact": "#c2415d",
    "axis_attenuation_norm_preserve": "#d97706",
    "additive_normalized": "#0f766e",
}
LABELS = {
    "axis_attenuation_exact": "axis attenuation (exact)",
    "axis_attenuation_norm_preserve": "axis attenuation (norm-preserving)",
    "additive_normalized": "additive normalized",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run popularity-axis attenuation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--second-seed-check",
        action="store_true",
        help="Compare MovieLens 1M random seeds 42/123 using simple metric curves, without statistical tests.",
    )
    parser.add_argument(
        "--temporal-ml100k",
        action="store_true",
        help="Check norm-preserving attenuation on MovieLens 100K temporal seed 42, at top-10/top-20.",
    )
    parser.add_argument(
        "--skip-compute",
        action="store_true",
        help="Regenerate aggregates and PNG figures from existing run outputs.",
    )
    return parser.parse_args()


def popularity_axis(
    item_embeddings: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
) -> torch.Tensor:
    """Return the unit direction from the long-tail centroid to the short-head
    centroid, computed on L2-normalized item embeddings."""
    normalized = steering.normalize_rows(item_embeddings.float())
    contrast = normalized[short_head].mean(0) - normalized[long_tail].mean(0)
    return steering.normalize_vector(contrast)


def attenuate_axis(
    item_embeddings: torch.Tensor,
    axis: torch.Tensor,
    strength: float,
    preserve_norm: bool,
) -> torch.Tensor:
    """Compress centered coordinates on ``axis`` while preserving orthogonal residuals."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("attenuation strength must be in [0, 1]")
    if abs(strength) <= steering.EPS:
        return item_embeddings.clone()

    coordinates = item_embeddings @ axis
    centered = coordinates - coordinates.mean()
    transformed = item_embeddings - strength * centered.unsqueeze(1) * axis
    if preserve_norm:
        original_norms = item_embeddings.norm(dim=1, keepdim=True)
        transformed = steering.normalize_rows(transformed) * original_norms
    return transformed


def validate_exact_transform(
    original: torch.Tensor,
    transformed: torch.Tensor,
    axis: torch.Tensor,
    strength: float,
) -> dict[str, float]:
    original_coordinates = original @ axis
    transformed_coordinates = transformed @ axis
    centered_original = original_coordinates - original_coordinates.mean()
    centered_transformed = transformed_coordinates - transformed_coordinates.mean()
    expected = (1.0 - strength) * centered_original
    residual_original = original - original_coordinates.unsqueeze(1) * axis
    residual_transformed = transformed - transformed_coordinates.unsqueeze(1) * axis
    return {
        "coordinate_std_ratio": float(
            centered_transformed.std(unbiased=False)
            / centered_original.std(unbiased=False).clamp(min=steering.EPS)
        ),
        "expected_coordinate_std_ratio": 1.0 - strength,
        "coordinate_identity_max_abs_error": float(
            (centered_transformed - expected).abs().max()
        ),
        "orthogonal_residual_max_abs_error": float(
            (residual_transformed - residual_original).abs().max()
        ),
    }


def score_identity_error(
    users: torch.Tensor,
    original: torch.Tensor,
    transformed: torch.Tensor,
    axis: torch.Tensor,
    strength: float,
) -> float:
    """Check the exact rank-one score update on a small deterministic slice."""
    sample_users = users[: min(32, len(users))]
    sample_items = original[: min(256, len(original))]
    transformed_items = transformed[: len(sample_items)]
    coordinates = original @ axis
    centered = coordinates[: len(sample_items)] - coordinates.mean()
    expected = sample_users @ sample_items.T - strength * (
        sample_users @ axis
    ).unsqueeze(1) * centered.unsqueeze(0)
    actual = sample_users @ transformed_items.T
    return float((actual - expected).abs().max())


def run_one(run: dict[str, object], out_dir: Path) -> None:
    run_id = str(run["run_id"])
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path, train_path, test_path = run_paths(run)
    for path in (checkpoint_path, train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(path)

    train, test, _, _ = steering.load_split(train_path, test_path)
    n_users = int(train["uidx"].max()) + 1
    n_items = int(train["iidx"].max()) + 1
    train_mask, target, item_counts = steering.build_eval_tensors(
        train, test, n_users, n_items
    )
    valid_users = torch.where((target > 0).any(dim=1))[0]

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    user_embeddings = state["user_embedding.weight"].float()
    item_embeddings = state["item_embedding.weight"][:-1].float()
    if user_embeddings.shape[0] != n_users or item_embeddings.shape[0] != n_items:
        raise ValueError(f"Embedding/split shape mismatch for {run_id}")

    short_head, long_tail = steering.compute_head_tail(item_counts, steering.POP_RATIO)
    axis = popularity_axis(item_embeddings, short_head, long_tail)
    baseline_topk, baseline_metrics = ablation.topk_and_metrics(
        user_embeddings,
        item_embeddings,
        train_mask,
        valid_users,
        target,
        item_counts,
        short_head,
        long_tail,
    )
    coordinates = item_embeddings @ axis
    log_popularity = torch.log(item_counts.clamp(min=1))
    coordinate_popularity_correlation = float(
        torch.corrcoef(torch.stack([coordinates, log_popularity]))[0, 1]
    )

    results: list[dict[str, float | int | str]] = []
    overlaps: list[dict[str, float | int | str]] = []
    for method in METHODS:
        preserve_norm = method.endswith("norm_preserve")
        for strength in LAMBDAS:
            transformed = attenuate_axis(
                item_embeddings, axis, strength, preserve_norm=preserve_norm
            )
            topk, metrics = ablation.topk_and_metrics(
                user_embeddings,
                transformed,
                train_mask,
                valid_users,
                target,
                item_counts,
                short_head,
                long_tail,
            )
            diagnostics = validate_exact_transform(
                item_embeddings, transformed, axis, strength
            )
            row: dict[str, float | int | str] = {
                "dataset": str(run["dataset"]),
                "seed": int(run["seed"]),
                "run_id": run_id,
                "test_splitting_strategy": str(run["split"]),
                "test_splitting_ratio": float(run["ratio"]),
                "method": method,
                "attenuation_strength": strength,
                "preserve_item_norm": preserve_norm,
                "axis_definition": "normalize(mean(normalized_head)-mean(normalized_tail))",
                "axis_coordinate_mean": float(coordinates.mean()),
                "axis_coordinate_std": float(coordinates.std(unbiased=False)),
                "axis_log_popularity_pearson": coordinate_popularity_correlation,
                "score_identity_max_abs_error": score_identity_error(
                    user_embeddings,
                    item_embeddings,
                    transformed,
                    axis,
                    strength,
                )
                if not preserve_norm
                else float("nan"),
                "n_users": n_users,
                "n_items": n_items,
                "n_valid_users": int(valid_users.numel()),
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                **diagnostics,
                **metrics,
            }
            ablation.add_relative_metrics(row, baseline_metrics)
            results.append(row)
            overlaps.append(
                {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "method": method,
                    "attenuation_strength": strength,
                    **ablation.ranking_overlap(baseline_topk, topk),
                }
            )

    results_df = pd.DataFrame(results)
    overlap_df = pd.DataFrame(overlaps)
    zero = results_df[results_df["attenuation_strength"].eq(0.0)]
    for metric, expected in baseline_metrics.items():
        if not np.allclose(zero[metric], expected, rtol=0, atol=1e-10):
            raise AssertionError(
                f"lambda=0 does not reproduce baseline {metric} for {run_id}"
            )
    exact = results_df[results_df["method"].eq("axis_attenuation_exact")]
    if exact["coordinate_identity_max_abs_error"].max() > 2e-5:
        raise AssertionError(f"Coordinate identity failed for {run_id}")
    if exact["orthogonal_residual_max_abs_error"].max() > 2e-5:
        raise AssertionError(f"Orthogonal residual changed for {run_id}")
    if exact["score_identity_max_abs_error"].max() > 2e-5:
        raise AssertionError(f"Score identity failed for {run_id}")

    results_df.to_csv(run_dir / "results.tsv", sep="\t", index=False)
    overlap_df.to_csv(run_dir / "ranking_overlap.tsv", sep="\t", index=False)
    metadata = {
        "purpose": "Test whether downweighting the empirical popularity-axis score component improves beyond-accuracy trade-offs.",
        "dataset": run["dataset"],
        "seed": run["seed"],
        "checkpoint": str(checkpoint_path),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "axis_definition": "normalize(mean(normalized_head)-mean(normalized_tail))",
        "transform_exact": "q_i' = q_i - lambda * (q_i^T b - mean_j(q_j^T b)) * b",
        "transform_control": "exact attenuation followed by restoration of each original item norm",
        "lambdas": list(LAMBDAS),
        "top_k": steering.K,
        "notes": [
            "All item embeddings are transformed; BPR weights and user embeddings remain fixed.",
            "For lambda<1 the ordering on the axis is preserved, while its centered score contribution is multiplied by 1-lambda.",
            "The norm-preserving control is not an exact rank-one score attenuation because the final rescaling is item-specific.",
        ],
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"[{run_id}] wrote {len(results_df)} configurations", flush=True)


def aggregate(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_frames = []
    overlap_frames = []
    for run in RANDOM_HOLDOUT_RUNS:
        run_dir = out_dir / "runs" / str(run["run_id"])
        result_frames.append(pd.read_csv(run_dir / "results.tsv", sep="\t"))
        overlap_frames.append(pd.read_csv(run_dir / "ranking_overlap.tsv", sep="\t"))
    results = pd.concat(result_frames, ignore_index=True)
    overlaps = pd.concat(overlap_frames, ignore_index=True)
    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    overlaps.to_csv(out_dir / "ranking_overlap.tsv", sep="\t", index=False)

    group_columns = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "attenuation_strength",
        "preserve_item_norm",
    ]
    value_columns = list(RAW_METRICS + RELATIVE_METRICS) + [
        "coordinate_std_ratio",
        "expected_coordinate_std_ratio",
        "coordinate_identity_max_abs_error",
        "orthogonal_residual_max_abs_error",
        "score_identity_max_abs_error",
        "axis_log_popularity_pearson",
    ]
    summary = ablation.aggregate_seed_statistics(results, group_columns, value_columns)
    overlap_summary = ablation.aggregate_seed_statistics(
        overlaps,
        ["dataset", "method", "attenuation_strength"],
        [
            "intersection_at_10",
            "jaccard_at_10",
            "users_with_changed_set_pct",
            "mean_items_replaced",
        ],
    )
    summary.to_csv(out_dir / "aggregate_summary.tsv", sep="\t", index=False)
    overlap_summary.to_csv(
        out_dir / "aggregate_ranking_overlap.tsv", sep="\t", index=False
    )
    return summary, overlap_summary


def load_additive_comparator(dataset: str = PLOT_DATASET) -> pd.DataFrame:
    if not COMPARATOR_PATH.exists():
        return pd.DataFrame()
    data = pd.read_csv(COMPARATOR_PATH, sep="\t")
    return data[
        data["dataset"].eq(dataset)
        & data["method"].eq("tail_only_additive_norm_preserve")
        & data["control_value"].ge(0)
    ].copy()


def annotate_strengths(ax: plt.Axes, data: pd.DataFrame, y_column: str) -> None:
    for _, row in data.iterrows():
        strength = float(row["attenuation_strength"])
        if not math.isclose(strength * 10, round(strength * 10), abs_tol=1e-9):
            continue
        x = float(row["ndcg_loss_pct_mean"])
        if not X_AXIS_VIEW[0] <= x <= X_AXIS_VIEW[1] or abs(x) < 1.0:
            continue
        ax.annotate(
            f"lambda={strength:.1f}",
            (x, float(row[y_column])),
            xytext=(5, 7),
            textcoords="offset points",
            fontsize=8,
            color=COLORS[str(row["method"])],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1},
        )


def plot_tradeoff(
    summary: pd.DataFrame,
    metric: str,
    label: str,
    suffix: str,
    figures: Path,
) -> Path:
    data = summary[summary["dataset"].eq(PLOT_DATASET)].copy()
    comparator = load_additive_comparator(PLOT_DATASET)
    y_column = f"{metric}_mean"
    fig, ax = plt.subplots(figsize=(10.8, 7.0))
    for method in METHODS:
        method_data = data[data["method"].eq(method)].sort_values(
            "attenuation_strength"
        )
        ax.plot(
            method_data["ndcg_loss_pct_mean"],
            method_data[y_column],
            color=COLORS[method],
            marker="o",
            linewidth=2.3,
            label=LABELS[method],
        )
        annotate_strengths(ax, method_data, y_column)
    if not comparator.empty:
        ax.plot(
            comparator["ndcg_loss_pct_mean"],
            comparator[y_column],
            color=COLORS["additive_normalized"],
            linestyle="--",
            marker="s",
            markersize=4,
            linewidth=1.9,
            alpha=0.85,
            label=LABELS["additive_normalized"],
        )
    ax.axvline(
        5.0, color="#dc2626", linestyle="--", linewidth=1.2, label="5% nDCG loss target"
    )
    ax.axhline(0.0, color="#94a3b8", linewidth=1.0)
    ax.scatter([0], [0], color="#111827", s=45, zorder=6, label="BPR baseline")
    ax.set_xlim(*X_AXIS_VIEW)
    ax.set_xticks(X_AXIS_TICKS)
    ax.set_xlabel("nDCG@10 loss (%)")
    ax.set_ylabel(label)
    visible_parts = [data[["ndcg_loss_pct_mean", y_column]]]
    if not comparator.empty:
        visible_parts.append(comparator[["ndcg_loss_pct_mean", y_column]])
    limits = visible_y_limits(pd.concat(visible_parts, ignore_index=True), y_column)
    if limits is not None:
        ax.set_ylim(*limits)
    fig.suptitle(f"MovieLens 1M - {label}", fontsize=17, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.925,
        "random_holdout, ratio=0.1; single seed.",
        ha="center",
        color="#64748b",
    )
    ax.grid(True, color="#e5e7eb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = figures / f"movielens_1m_{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mechanism(
    summary: pd.DataFrame, overlaps: pd.DataFrame, figures: Path
) -> Path:
    data = summary[summary["dataset"].eq(PLOT_DATASET)].copy()
    overlap = overlaps[overlaps["dataset"].eq(PLOT_DATASET)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.3))
    for method in METHODS:
        current = data[data["method"].eq(method)].sort_values("attenuation_strength")
        current_overlap = overlap[overlap["method"].eq(method)].sort_values(
            "attenuation_strength"
        )
        axes[0].plot(
            current["attenuation_strength"],
            current["coordinate_std_ratio_mean"],
            color=COLORS[method],
            marker="o",
            linewidth=2.2,
            label=LABELS[method],
        )
        axes[1].plot(
            current["attenuation_strength"],
            current["ndcg_loss_pct_mean"],
            color=COLORS[method],
            marker="o",
            linewidth=2.2,
        )
        axes[2].plot(
            current_overlap["attenuation_strength"],
            current_overlap["intersection_at_10_mean"] * 100,
            color=COLORS[method],
            marker="o",
            linewidth=2.2,
        )
    axes[0].plot(
        LAMBDAS,
        [1 - value for value in LAMBDAS],
        color="#334155",
        linestyle=":",
        label="exact target: 1-lambda",
    )
    axes[0].set_title("Popularity-axis spread", fontweight="bold")
    axes[0].set_ylabel("Centered coordinate std / baseline")
    axes[1].set_title("Accuracy cost", fontweight="bold")
    axes[1].set_ylabel("nDCG@10 loss (%)")
    axes[1].axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.1)
    axes[2].set_title("Ranking stability", fontweight="bold")
    axes[2].set_ylabel("Shared items with BPR top-10 (%)")
    axes[2].set_ylim(0, 102)
    for ax in axes:
        ax.set_xlabel("Attenuation strength lambda")
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.84))
    fig.suptitle(
        "MovieLens 1M - popularity-axis attenuation mechanism",
        fontsize=18,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.91,
        "random_holdout, ratio=0.1; single seed.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.73])
    path = figures / "movielens_1m_mechanism.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_readme(out_dir: Path, produced: list[Path]) -> None:
    lines = [
        "# Popularity-axis attenuation",
        "",
        "This post-hoc experiment compresses only the centered item coordinate on the established normalized head-minus-tail axis. BPR is not retrained.",
        "",
        "## Methods",
        "",
        "- `axis_attenuation_exact`: exact rank-one attenuation; orthogonal item components are unchanged.",
        "- `axis_attenuation_norm_preserve`: the same attenuation followed by restoration of each original item norm.",
        "",
        "For the exact method, strength `lambda` multiplies the centered axis contribution to every score by `1-lambda`. It preserves the item order on that axis for `lambda < 1`, but changes its weight relative to the remaining embedding dimensions.",
        "",
        "## Outputs",
        "",
        "- `runs/*/results.tsv`: per-run metrics and algebraic diagnostics;",
        "- `runs/*/ranking_overlap.tsv`: top-10 overlap with BPR;",
        "- `aggregate_results.tsv`: all dataset/seed rows;",
        "- `aggregate_summary.tsv`: mean/std only across matching dataset and split;",
        "- `aggregate_ranking_overlap.tsv`: ranking stability;",
        "- `comparison_at_5pct.tsv`: curve values linearly interpolated at exactly 5% nDCG loss;",
        "- `figures/*.png`: MovieLens 1M static plots.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- `{path.relative_to(out_dir)}`" for path in produced)
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def interpolate_at_loss(data: pd.DataFrame, loss: float = 5.0) -> dict[str, float]:
    """Interpolate measured curve values at a common nDCG-loss budget."""
    ordered = data.sort_values("ndcg_loss_pct_mean").drop_duplicates(
        "ndcg_loss_pct_mean"
    )
    x = ordered["ndcg_loss_pct_mean"].to_numpy(float)
    if len(x) < 2 or loss < x.min() or loss > x.max():
        raise ValueError(f"Cannot interpolate at {loss}% from observed loss range")
    row = {"ndcg_loss_pct": loss}
    for metric in [name for name, _, _ in PLOT_METRICS]:
        row[metric] = float(
            np.interp(loss, x, ordered[f"{metric}_mean"].to_numpy(float))
        )
    return row


def write_common_loss_comparison(summary: pd.DataFrame, out_dir: Path) -> None:
    rows: list[dict[str, float | str]] = []
    for dataset in sorted(summary["dataset"].unique()):
        data = summary[summary["dataset"].eq(dataset)]
        for method in METHODS:
            row: dict[str, float | str] = {"dataset": dataset, "method": method}
            row.update(interpolate_at_loss(data[data["method"].eq(method)]))
            rows.append(row)
        comparator = load_additive_comparator(dataset)
        if not comparator.empty:
            row = {"dataset": dataset, "method": "additive_normalized"}
            row.update(interpolate_at_loss(comparator))
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "comparison_at_5pct.tsv", sep="\t", index=False)


def joint_improvements(data: pd.DataFrame) -> pd.DataFrame:
    """Report joint measured gains, distinguishing some metrics from all five."""
    result = data.copy()
    result["ndcg_binary_gain_pct"] = -result["ndcg_binary_loss_pct"]
    result["ndcg_graded_gain_pct"] = -result["ndcg_loss_pct"]
    columns = [name for name, _, _ in PLOT_METRICS]
    result["beyond_metrics_improved"] = result[columns].gt(0).sum(axis=1)
    result["all_five_beyond_improve"] = result["beyond_metrics_improved"].eq(5)
    return result[
        result["ndcg_binary_gain_pct"].gt(0) & result["beyond_metrics_improved"].gt(0)
    ]


def evaluate_norm_preserving_checkpoint(
    run: dict[str, object],
    base: Path,
    training_config: Path,
    top_ks: tuple[int, ...],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Share the descriptive checkpoint check across seed and split replications."""
    from scripts.steering import run_covariance_aware_attenuation as experiment

    method = "axis_attenuation_norm_preserve"
    checkpoints = list((base / "serialized").glob("*.pth"))
    if len(checkpoints) != 1:
        raise ValueError("Expected one completed BPR checkpoint")
    train_path, test_path = base / "split/train.tsv", base / "split/test.tsv"
    train, test, raw_users, raw_items = steering.load_split(train_path, test_path)
    if (
        train.duplicated(["uidx", "iidx"]).any()
        or test.duplicated(["uidx", "iidx"]).any()
    ):
        raise ValueError("Repeated user-item pairs in the split")
    if not train.merge(test, on=["uidx", "iidx"]).empty:
        raise ValueError("Train/test interactions overlap")
    if run["split"] == "temporal_holdout":
        last_train = train.groupby("uidx").timestamp.max()
        first_test = test.groupby("uidx").timestamp.min()
        if (first_test < last_train.loc[first_test.index]).any():
            raise ValueError("Temporal ordering violated")
    state = torch.load(checkpoints[0], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    if len(users) != len(raw_users) or len(items) != len(raw_items):
        raise ValueError("Checkpoint and split dimensions disagree")
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=len(items)
    ).float()
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    axis = popularity_axis(items, head, tail)
    contexts = {
        k: experiment.sparse_eval_context(test, len(users), len(items), top_k=k)
        for k in top_ks
    }
    valid = contexts[max(top_ks)]["valid"]
    transforms = {
        (method, strength): attenuate_axis(items, axis, strength, True)
        for strength in LAMBDAS
    }
    torch.testing.assert_close(transforms[(method, 0.0)], items, rtol=0, atol=0)
    norm_error = max(
        float((q.norm(dim=1) - items.norm(dim=1)).abs().max())
        for q in transforms.values()
    )
    for q in transforms.values():
        torch.testing.assert_close(
            q.norm(dim=1), items.norm(dim=1), rtol=1e-5, atol=1e-6
        )
    ranked = experiment.batched_transformed_topk(
        users,
        items,
        train,
        valid,
        transforms,
        batch_size=min(256, len(users)),
        top_k=max(top_ks),
    )
    seen = experiment.sparse.csr_matrix(
        (np.ones(len(train)), (train.uidx, train.iidx)),
        shape=(len(users), len(items)),
    )[valid]
    for topk in ranked.values():
        recs = topk.numpy()
        if np.any(np.diff(np.sort(recs, axis=1), axis=1) == 0):
            raise AssertionError("Duplicated items in recommendations")
        user_rows = np.broadcast_to(np.arange(len(recs))[:, None], recs.shape).copy()
        if seen[user_rows, recs.copy()].sum() != 0:
            raise AssertionError("Observed train items in recommendations")
    rows = []
    for k, context in contexts.items():
        np.testing.assert_array_equal(context["valid"], valid)
        baseline = experiment.corrected_metrics_sparse(
            ranked[(method, 0.0)][:, :k],
            context,
            counts,
            head,
            tail,
            len(users),
            len(items),
        )
        for (_, strength), topk in ranked.items():
            metrics = experiment.corrected_metrics_sparse(
                topk[:, :k],
                context,
                counts,
                head,
                tail,
                len(users),
                len(items),
            )
            row = {
                "dataset": run["dataset"],
                "seed": run["seed"],
                "method": method,
                "run_id": run["run_id"],
                "test_splitting_strategy": run["split"],
                "test_splitting_ratio": run["ratio"],
                "top_k": k,
                "lambda": strength,
                "parameter_name": "lambda",
                "parameter_value": strength,
                **metrics,
            }
            ablation.add_relative_metrics(row, baseline)
            row["ndcg_binary_loss_pct"] = ablation.safe_relative(
                metrics["nDCG_binary"], baseline["nDCG_binary"], False
            )
            rows.append(row)
    data = pd.DataFrame(rows)
    zeros = data[data["lambda"].eq(0)]
    if not np.allclose(
        zeros[["ndcg_binary_loss_pct", *[c for c, _, _ in PLOT_METRICS]]], 0
    ):
        raise AssertionError("Zero control differs from baseline")
    parameter_files = list((base / "params").glob("Overall_Params_*.json"))
    if len(parameter_files) != 1:
        raise ValueError("Expected one persisted training-parameter record")
    metadata = {
        "purpose": "Descriptive check of small-lambda norm-preserving gains; no statistical tests.",
        "checkpoint": str(checkpoints[0]),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "checkpoint_sha256": hashlib.sha256(checkpoints[0].read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "training_config": str(training_config),
        "training_parameters": json.loads(parameter_files[0].read_text())["BPR"],
        **run,
        "lambdas": LAMBDAS,
        "top_ks": top_ks,
        "n_users_evaluated": len(valid),
        "n_users": len(users),
        "n_items": len(items),
        "n_train": len(train),
        "n_test_evaluated": len(test),
        "n_test_saved": len(pd.read_csv(test_path, sep="\t")),
        "max_item_norm_abs_error": norm_error,
        "checkpoint_selection": "Historical WarpRec sampled graded metric; not steering gains.",
        "primary_accuracy": "Binary nDCG; graded nDCG retained in TSV.",
        "popreo": "Relevant recovered recommendations divided by relevant test items per popularity group.",
        "checks": "Null transform, original norms, train/test disjointness, unique unseen recommendations; temporal order when applicable.",
    }
    return data, metadata


def plot_norm_preserving_changes(
    data: pd.DataFrame,
    figures: Path,
    series_column: str,
    series: tuple,
    title: str,
    subtitle: str,
    filename: str,
    max_strength: float = 0.20,
) -> None:
    """Use the same six metric panels for descriptive seed and cutoff checks."""
    from scripts.steering import run_covariance_aware_attenuation as experiment

    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    panels = [
        ("ndcg_binary_gain_pct", "Binary nDCG gain (%)"),
        *[(name, heading) for name, heading, _ in PLOT_METRICS],
    ]
    for ax, (column, heading) in zip(axes.flat, panels):
        for value, color, label in series:
            group = data[
                data[series_column].eq(value) & data["lambda"].le(max_strength)
            ].sort_values("lambda")
            ax.plot(
                group["lambda"], group[column], color=color, marker="o", label=label
            )
        experiment.configure(ax)
        ticks = np.arange(
            0, max_strength + 1e-8, 0.05 if max_strength <= 0.20 else 0.10
        )
        ax.set(
            title=heading,
            xlabel="Attenuation strength λ",
            xlim=(0, max_strength),
            xticks=ticks,
        )
    fig.suptitle(title, y=0.99, fontsize=21, fontweight="bold")
    fig.text(0.5, 0.955, subtitle, ha="center", fontsize=12, color="#64748b")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=len(series),
        bbox_to_anchor=(0.5, 0.93),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(figures / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_second_seed_check(out_dir: Path, skip_compute: bool) -> None:
    """Reuse production transforms and metrics for a descriptive seed replication."""
    method = "axis_attenuation_norm_preserve"
    if not skip_compute:
        new_base = (
            ROOT / "experiments/warprec/second_seed_validation/movielens_1m_seed_123"
        )
        new, metadata = evaluate_norm_preserving_checkpoint(
            {
                "dataset": "movielens_1m",
                "seed": 123,
                "run_id": "movielens_1m_seed_123",
                "split": "random_holdout",
                "ratio": 0.1,
            },
            new_base,
            ROOT / "config/warprec/movielens_1m_random_seed_123.yml",
            (10,),
        )
        source = (
            ROOT
            / "experiments/steering/topk_sensitivity/runs/movielens_1m_seed_42/results.tsv"
        )
        old = pd.read_csv(source, sep="\t")
        old = old[old["method"].eq(method) & old["top_k"].eq(10)].copy()
        pd.concat([old, new], ignore_index=True).to_csv(
            out_dir / "results.tsv", sep="\t", index=False
        )
        metadata.update(
            seed_42_results=str(source),
            new_seed=123,
            top_k=10,
            changes="Both random split and BPR training seed change; not initialization-only robustness.",
        )
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    data = pd.read_csv(out_dir / "results.tsv", sep="\t")
    data["ndcg_binary_gain_pct"] = -data["ndcg_binary_loss_pct"]
    joint_improvements(data).to_csv(
        out_dir / "joint_improvements.tsv", sep="\t", index=False
    )
    figures = cleanup_static_figures(out_dir)
    plot_norm_preserving_changes(
        data,
        figures,
        "seed",
        ((42, "#64748b", "Seed 42"), (123, "#b7791f", "Seed 123")),
        "MovieLens 1M - norm-preserving attenuation, second seed",
        "random_holdout, ratio=0.1; top-10. Positive values indicate improvement over each seed's baseline.",
        "movielens_1m_random_second_seed_small_lambda.png",
    )
    (out_dir / "README.md").write_text(
        "# MovieLens 1M: second random-holdout seed\n"
        "Compare norm-preserving attenuation against BPR without steering separately for seeds 42/123. "
        "Seed 123 changes both training and random split, with the same BPR hyperparameters. "
        "Primary accuracy is binary nDCG@10; full-catalog recommendations exclude train items.\n"
        "The unchanged historical lambda grid is 0, 0.05, ..., 1. The PNG zooms to [0, 0.20]. "
        "Positive metric changes mean improvement. All measured points remain in results.tsv. "
        "joint_improvements.tsv distinguishes improvement of some beyond-accuracy metrics from all five. "
        "No bootstrap, significance tests, interpolation or new parameter selection is performed. "
        "Two seeds are a descriptive robustness check, not proof of general improvement.\n"
        "Reproduce: `uv run python -m scripts.steering.run_popularity_axis_attenuation --second-seed-check`; "
        "add `--skip-compute` to regenerate the PNG from results.\n",
        encoding="utf-8",
    )
    print(f"Wrote second-seed check to {out_dir}")


def run_temporal_ml100k_check(out_dir: Path, skip_compute: bool) -> None:
    """Check the same historical strength grid on a new temporal checkpoint."""
    if not skip_compute:
        run = {
            "dataset": "movielens_100k",
            "seed": 42,
            "run_id": "movielens_100k_temporal_seed_42",
            "split": "temporal_holdout",
            "ratio": 0.1,
        }
        data, metadata = evaluate_norm_preserving_checkpoint(
            run,
            ROOT / "experiments/warprec/temporal_validation" / run["run_id"],
            ROOT / "config/warprec/movielens_100k_temporal_seed_42.yml",
            (10, 20),
        )
        data.to_csv(out_dir / "results.tsv", sep="\t", index=False)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    data = pd.read_csv(out_dir / "results.tsv", sep="\t")
    data["ndcg_binary_gain_pct"] = -data["ndcg_binary_loss_pct"]
    data["ndcg_graded_gain_pct"] = -data["ndcg_loss_pct"]
    joint_improvements(data).to_csv(
        out_dir / "joint_improvements.tsv", sep="\t", index=False
    )
    nonzero = data[data["lambda"].gt(0)]
    maxima = nonzero.loc[nonzero.groupby("top_k")["ndcg_binary_gain_pct"].idxmax()]
    maxima.to_csv(out_dir / "observed_maxima.tsv", sep="\t", index=False)
    plot_norm_preserving_changes(
        data,
        cleanup_static_figures(out_dir),
        "top_k",
        ((10, "#2563eb", "Top-10"), (20, "#b7791f", "Top-20")),
        "MovieLens 100K - norm-preserving attenuation",
        "temporal_holdout, ratio=0.1; seed 42. Changes relative to recommendations without steering.",
        "movielens_100k_temporal_small_lambda.png",
        max_strength=0.50,
    )
    (out_dir / "README.md").write_text(
        "# MovieLens 100K: temporal small-lambda check\n"
        "Question: do the small norm-preserving binary nDCG gains also appear on temporal holdout?\n"
        "A new BPR is trained on temporal_holdout=0.1, seed 42, with the historical hyperparameters. "
        "Steering uses the frozen checkpoint and train-only popularity/axis; no steering retraining.\n"
        "21 strengths 0,0.05,...,1 are evaluated at top-10 and top-20 (42 configurations). "
        "Both cutoffs use prefixes of the same ranking, each compared to its own no-steering baseline. "
        "The catalog is all train-observed items minus user-observed train items. "
        "Binary nDCG is primary; graded nDCG and corrected PopREO are saved as controls.\n"
        "The PNG zooms to lambda<=0.50 to include the positive region and its end; full results remain in results.tsv. "
        "joint_improvements.tsv reports measured binary gains plus some/all five beyond-accuracy gains. "
        "observed_maxima.tsv contains descriptive best nonzero points, not independent validation. "
        "No interpolation, new significance tests or parameter refinement. One checkpoint cannot show generality.\n"
        "Train: from the repository root, `python -m warprec.run -c config/warprec/movielens_100k_temporal_seed_42.yml -p train`.\n"
        "Evaluate: `uv run python -m scripts.steering.run_popularity_axis_attenuation --temporal-ml100k`; "
        "add `--skip-compute` to replot saved results. Earlier experiments remain unchanged.\n"
        "![Small-lambda changes](figures/movielens_100k_temporal_small_lambda.png)\n",
    )
    print(
        maxima[["top_k", "lambda", "ndcg_binary_gain_pct"]].to_string(index=False),
        flush=True,
    )
    print(f"Wrote temporal check to {out_dir}")


def main() -> None:
    args = parse_args()
    if args.second_seed_check and args.temporal_ml100k:
        raise ValueError("Choose a seed replication or temporal check, not both")
    if args.temporal_ml100k:
        destination = (
            ROOT / "experiments/steering/norm_preserving_temporal_100k"
            if args.out_dir == OUT_DIR
            else args.out_dir
        )
        destination.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        with torch.inference_mode():
            run_temporal_ml100k_check(destination, args.skip_compute)
        return
    if args.second_seed_check:
        destination = (
            ROOT / "experiments/steering/norm_preserving_second_seed"
            if args.out_dir == OUT_DIR
            else args.out_dir
        )
        destination.mkdir(parents=True, exist_ok=True)
        run_second_seed_check(destination, args.skip_compute)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    if not args.skip_compute:
        for run in RANDOM_HOLDOUT_RUNS:
            run_one(run, args.out_dir)
    summary, overlaps = aggregate(args.out_dir)
    write_common_loss_comparison(summary, args.out_dir)
    figures = cleanup_static_figures(args.out_dir)
    produced = [
        plot_tradeoff(summary, metric, label, suffix, figures)
        for metric, label, suffix in PLOT_METRICS
    ]
    produced.append(plot_mechanism(summary, overlaps, figures))
    (figures / "FIGURES.md").write_text(
        "# Figures\n\n" + "\n".join(f"- `{path.name}`" for path in produced) + "\n",
        encoding="utf-8",
    )
    write_readme(args.out_dir, produced)
    print(f"Wrote experiment to {args.out_dir}")


if __name__ == "__main__":
    main()
