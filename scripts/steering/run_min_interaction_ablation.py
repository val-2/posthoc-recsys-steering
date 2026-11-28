#!/usr/bin/env python3
"""Ablate minimum train interactions used for steering estimation.

The threshold filters only the canonical cumulative-80 head/tail groups used to
estimate centroids and the first angular axis. BPR embeddings, the catalog, the
long-tail steering mask, and metric groups stay fixed. The angular residual PCA
continues to use the full item space so this experiment isolates centroid noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.plots import plot_steering_comparison as base_plots  # noqa: E402
from scripts.steering import run_direction_group_ablation as ablation  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    RANDOM_HOLDOUT_RUNS,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_static_figures,
    fit_pca_2d,
    run_paths,
    visible_y_limits,
)

OUT_DIR = ROOT / "experiments/steering/min_interaction_ablation"
MIN_INTERACTIONS = (0, 5, 10, 20)
REFERENCE_THRESHOLD = 0
PLOT_DATASET = "movielens_1m"
METRIC_PLOT_DATASETS = ("movielens_100k", "movielens_1m")
COMPACT_CLUSTER_PC1_MAX = -1.6
LOSS_TARGETS = (1.0, 2.0, 3.0, 4.0, 5.0)
MAX_TARGET_DISTANCE = 0.75
MAX_PAIR_LOSS_GAP = 0.50

THRESHOLD_COLORS = {
    0: "#334155",
    5: "#0f766e",
    10: "#d97706",
    20: "#c2415d",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the minimum-interaction ablation."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--skip-compute",
        action="store_true",
        help="Regenerate aggregate TSV files and plots from run outputs.",
    )
    return parser.parse_args()


def compact_tail_cluster(
    item_embeddings: torch.Tensor,
    item_counts: torch.Tensor,
    canonical_tail: torch.Tensor,
) -> torch.Tensor:
    """Return the descriptive MovieLens tail cluster after orienting PC1 by popularity."""
    pca = fit_pca_2d(item_embeddings)
    pc1 = pca["projected"][:, 0]
    log_popularity = torch.log1p(item_counts)
    correlation = torch.corrcoef(torch.stack([pc1, log_popularity]))[0, 1]
    if correlation < 0:
        pc1 = -pc1
    return canonical_tail[pc1[canonical_tail] <= COMPACT_CLUSTER_PC1_MAX]


def group_statistics(
    run: dict[str, object],
    threshold: int,
    item_counts: torch.Tensor,
    canonical_head: torch.Tensor,
    canonical_tail: torch.Tensor,
    estimation_head: torch.Tensor,
    estimation_tail: torch.Tensor,
    compact_cluster: torch.Tensor,
) -> dict[str, float | int | str]:
    total_interactions = float(item_counts.sum())
    compact_retained = compact_cluster[item_counts[compact_cluster] >= threshold]

    def group_values(
        prefix: str, original: torch.Tensor, filtered: torch.Tensor
    ) -> dict[str, float | int]:
        counts = item_counts[filtered]
        return {
            f"n_{prefix}_original": int(original.numel()),
            f"n_{prefix}_estimation": int(filtered.numel()),
            f"{prefix}_retained_pct": float(filtered.numel() / original.numel() * 100),
            f"{prefix}_excluded": int(original.numel() - filtered.numel()),
            f"{prefix}_interaction_share_pct": float(
                counts.sum() / total_interactions * 100
            ),
            f"{prefix}_interactions_mean": float(counts.mean()),
            f"{prefix}_interactions_median": float(counts.median()),
            f"{prefix}_interactions_min": float(counts.min()),
            f"{prefix}_interactions_max": float(counts.max()),
        }

    row: dict[str, float | int | str] = {
        "dataset": str(run["dataset"]),
        "seed": int(run["seed"]),
        "run_id": str(run["run_id"]),
        "min_interactions": threshold,
        "compact_cluster_pc1_max": COMPACT_CLUSTER_PC1_MAX,
        "compact_cluster_total": int(compact_cluster.numel()),
        "compact_cluster_retained": int(compact_retained.numel()),
        "compact_cluster_excluded": int(
            compact_cluster.numel() - compact_retained.numel()
        ),
        "compact_cluster_excluded_pct": (
            float(
                (compact_cluster.numel() - compact_retained.numel())
                / compact_cluster.numel()
                * 100
            )
            if compact_cluster.numel()
            else float("nan")
        ),
    }
    row.update(group_values("head", canonical_head, estimation_head))
    row.update(group_values("tail", canonical_tail, estimation_tail))
    return row


def prepare_geometry(
    item_embeddings: torch.Tensor,
    groups: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[int, dict[str, object]]:
    normalized_items = steering.normalize_rows(item_embeddings)
    prepared: dict[int, dict[str, object]] = {}
    for threshold, (head, tail) in groups.items():
        raw_contrast = item_embeddings[head].mean(0) - item_embeddings[tail].mean(0)
        normalized_contrast = normalized_items[head].mean(0) - normalized_items[
            tail
        ].mean(0)
        prepared[threshold] = {
            "raw_contrast": raw_contrast,
            "raw_direction": raw_contrast,
            "normalized_contrast": normalized_contrast,
            "normalized_direction": steering.normalize_vector(normalized_contrast),
            "raw_plane": steering.compute_angular_plane(
                item_embeddings, head, tail, "item_pca_residual", normalize_items=False
            ),
            "normalized_plane": steering.compute_angular_plane(
                item_embeddings, head, tail, "item_pca_residual", normalize_items=True
            ),
        }
    return prepared


def geometry_rows(
    run: dict[str, object], prepared: dict[int, dict[str, object]]
) -> list[dict[str, float | int | str]]:
    reference = prepared[REFERENCE_THRESHOLD]
    rows: list[dict[str, float | int | str]] = []
    for threshold, current in prepared.items():
        if threshold == REFERENCE_THRESHOLD:
            raw_cosine = 1.0
            normalized_cosine = 1.0
            identical_plane = {
                "b1_cosine": 1.0,
                "b1_angle_deg": 0.0,
                "b2_abs_cosine": 1.0,
                "principal_angle_min_deg": 0.0,
                "principal_angle_max_deg": 0.0,
                "projector_frobenius_distance": 0.0,
            }
            raw_plane = identical_plane
            normalized_plane = identical_plane
        else:
            raw_cosine = float(
                torch.dot(
                    steering.normalize_vector(reference["raw_contrast"]),
                    steering.normalize_vector(current["raw_contrast"]),
                )
            )
            normalized_cosine = float(
                torch.dot(
                    reference["normalized_direction"], current["normalized_direction"]
                )
            )
            raw_plane = ablation.principal_plane_comparison(
                reference["raw_plane"], current["raw_plane"]
            )
            normalized_plane = ablation.principal_plane_comparison(
                reference["normalized_plane"], current["normalized_plane"]
            )
        row: dict[str, float | int | str] = {
            "dataset": str(run["dataset"]),
            "seed": int(run["seed"]),
            "run_id": str(run["run_id"]),
            "min_interactions": threshold,
            "raw_vector_norm": float(current["raw_contrast"].norm()),
            "raw_vector_norm_ratio_to_0": float(
                current["raw_contrast"].norm() / reference["raw_contrast"].norm()
            ),
            "raw_direction_cosine_to_0": raw_cosine,
            "raw_direction_angle_to_0_deg": float(
                torch.rad2deg(torch.acos(torch.tensor(raw_cosine).clamp(-1.0, 1.0)))
            ),
            "normalized_contrast_norm": float(current["normalized_contrast"].norm()),
            "normalized_contrast_norm_ratio_to_0": float(
                current["normalized_contrast"].norm()
                / reference["normalized_contrast"].norm()
            ),
            "normalized_direction_cosine_to_0": normalized_cosine,
            "normalized_direction_angle_to_0_deg": float(
                torch.rad2deg(
                    torch.acos(torch.tensor(normalized_cosine).clamp(-1.0, 1.0))
                )
            ),
        }
        for prefix, comparison in (
            ("angular_raw", raw_plane),
            ("angular_normalized", normalized_plane),
        ):
            for name, value in comparison.items():
                row[f"{prefix}_{name}_to_0"] = value
        rows.append(row)
    return rows


def validate_zero_controls(
    method: str,
    topk_by_threshold: dict[int, torch.Tensor],
    metrics_by_threshold: dict[int, dict[str, float]],
    baseline_topk: torch.Tensor,
    baseline_metrics: dict[str, float],
) -> None:
    for threshold in MIN_INTERACTIONS:
        if not torch.equal(topk_by_threshold[threshold], baseline_topk):
            raise AssertionError(
                f"Zero-control ranking mismatch: {method}, min={threshold}"
            )
        for metric in ablation.RAW_METRICS:
            if (
                abs(metrics_by_threshold[threshold][metric] - baseline_metrics[metric])
                > 1e-9
            ):
                raise AssertionError(
                    f"Zero-control metric mismatch: {method}, min={threshold}, {metric}"
                )


def run_one(run: dict[str, object], out_dir: Path) -> None:
    run_id = str(run["run_id"])
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path, train_path, test_path = run_paths(run)

    train, test, raw_users, raw_items = steering.load_split(train_path, test_path)
    n_users = len(raw_users)
    n_items = len(raw_items)
    train_mask, target, item_counts = steering.build_eval_tensors(
        train, test, n_users, n_items
    )
    valid_users = torch.where((target > 0).any(dim=1))[0]

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    user_embeddings = state["user_embedding.weight"].float()
    item_embeddings = state["item_embedding.weight"][:-1].float()
    if user_embeddings.shape[0] != n_users or item_embeddings.shape[0] != n_items:
        raise ValueError(f"Embedding/split shape mismatch for {run_id}")

    canonical_head, canonical_tail = steering.compute_head_tail(
        item_counts, steering.POP_RATIO
    )
    groups = {
        threshold: steering.filter_direction_estimation_groups(
            canonical_head, canonical_tail, item_counts, threshold
        )
        for threshold in MIN_INTERACTIONS
    }
    compact_cluster = compact_tail_cluster(item_embeddings, item_counts, canonical_tail)
    group_rows = [
        group_statistics(
            run,
            threshold,
            item_counts,
            canonical_head,
            canonical_tail,
            *groups[threshold],
            compact_cluster,
        )
        for threshold in MIN_INTERACTIONS
    ]
    prepared = prepare_geometry(item_embeddings, groups)
    run_geometry = geometry_rows(run, prepared)

    baseline_topk, baseline_metrics = ablation.topk_and_metrics(
        user_embeddings,
        item_embeddings,
        train_mask,
        valid_users,
        target,
        item_counts,
        canonical_head,
        canonical_tail,
    )

    result_rows: list[dict[str, float | int | str]] = []
    overlap_rows: list[dict[str, float | int | str]] = []
    for method, spec in ablation.METHODS.items():
        print(f"[{run_id}] {method}", flush=True)
        for control in spec["controls"]:
            topk_by_threshold: dict[int, torch.Tensor] = {}
            metrics_by_threshold: dict[int, dict[str, float]] = {}
            for threshold in MIN_INTERACTIONS:
                modified = ablation.steered_embeddings(
                    method,
                    float(control),
                    item_embeddings,
                    canonical_tail,
                    prepared[threshold],
                )
                topk, metrics = ablation.topk_and_metrics(
                    user_embeddings,
                    modified,
                    train_mask,
                    valid_users,
                    target,
                    item_counts,
                    canonical_head,
                    canonical_tail,
                )
                topk_by_threshold[threshold] = topk
                metrics_by_threshold[threshold] = metrics
                estimation_head, estimation_tail = groups[threshold]
                row: dict[str, float | int | str] = {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "test_splitting_strategy": str(run["split"]),
                    "test_splitting_ratio": float(run["ratio"]),
                    "direction_group_strategy": "cumulative_80",
                    "min_interactions": threshold,
                    "method": method,
                    "family": str(spec["family"]),
                    "normalization": str(spec["normalization"]),
                    "control_name": str(spec["control_name"]),
                    "control_value": float(control),
                    "n_estimation_head": int(estimation_head.numel()),
                    "n_estimation_tail": int(estimation_tail.numel()),
                    "n_application_tail": int(canonical_tail.numel()),
                    "n_evaluation_head": int(canonical_head.numel()),
                    "n_evaluation_tail": int(canonical_tail.numel()),
                    "n_valid_users": int(valid_users.numel()),
                }
                row.update(metrics)
                ablation.add_relative_metrics(row, baseline_metrics)
                result_rows.append(row)

            if abs(float(control)) <= steering.EPS:
                validate_zero_controls(
                    method,
                    topk_by_threshold,
                    metrics_by_threshold,
                    baseline_topk,
                    baseline_metrics,
                )
            for threshold in MIN_INTERACTIONS:
                overlap_rows.append(
                    {
                        "dataset": str(run["dataset"]),
                        "seed": int(run["seed"]),
                        "run_id": run_id,
                        "min_interactions": threshold,
                        "reference_min_interactions": REFERENCE_THRESHOLD,
                        "method": method,
                        "family": str(spec["family"]),
                        "normalization": str(spec["normalization"]),
                        "control_name": str(spec["control_name"]),
                        "control_value": float(control),
                        **ablation.ranking_overlap(
                            topk_by_threshold[REFERENCE_THRESHOLD],
                            topk_by_threshold[threshold],
                        ),
                    }
                )

    results = pd.DataFrame(result_rows)
    overlaps = pd.DataFrame(overlap_rows)
    unique_keys = ["min_interactions", "method", "control_value"]
    if results.duplicated(unique_keys).any():
        raise AssertionError(f"Duplicate configurations in {run_id}")
    expected = len(MIN_INTERACTIONS) * sum(
        len(spec["controls"]) for spec in ablation.METHODS.values()
    )
    if len(results) != expected:
        raise AssertionError(
            f"Expected {expected} rows in {run_id}, found {len(results)}"
        )

    results.to_csv(run_dir / "results.tsv", sep="\t", index=False)
    overlaps.to_csv(run_dir / "ranking_overlap.tsv", sep="\t", index=False)
    pd.DataFrame(group_rows).to_csv(run_dir / "group_stats.tsv", sep="\t", index=False)
    pd.DataFrame(run_geometry).to_csv(run_dir / "geometry.tsv", sep="\t", index=False)
    metadata = {
        "purpose": "Minimum-interaction ablation for centroid estimation without BPR retraining.",
        "dataset": str(run["dataset"]),
        "seed": int(run["seed"]),
        "run_id": run_id,
        "checkpoint": str(checkpoint_path),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "direction_group_strategy": "cumulative_80",
        "min_interactions": list(MIN_INTERACTIONS),
        "interaction_count_source": "training split only",
        "application_group": "unfiltered canonical cumulative_80 long-tail",
        "evaluation_groups": "unfiltered canonical cumulative_80 head/long-tail",
        "angular_b2_population": "all item embeddings after residualization against filtered-centroid b1",
        "alphas": ablation.ALPHAS,
        "degrees": ablation.DEGREES,
        "top_k": steering.K,
        "n_users": n_users,
        "n_items": n_items,
        "n_valid_users": int(valid_users.numel()),
        "sanity_checks": {
            "all_zero_controls_match_bpr_metrics": True,
            "all_zero_controls_match_bpr_rankings": True,
            "unique_method_parameter_rows": True,
            "recommendations_per_user": steering.K,
        },
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def load_run_outputs(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results: list[pd.DataFrame] = []
    overlaps: list[pd.DataFrame] = []
    groups: list[pd.DataFrame] = []
    geometry: list[pd.DataFrame] = []
    for run in RANDOM_HOLDOUT_RUNS:
        run_dir = out_dir / "runs" / str(run["run_id"])
        results.append(pd.read_csv(run_dir / "results.tsv", sep="\t"))
        overlaps.append(pd.read_csv(run_dir / "ranking_overlap.tsv", sep="\t"))
        groups.append(pd.read_csv(run_dir / "group_stats.tsv", sep="\t"))
        geometry.append(pd.read_csv(run_dir / "geometry.tsv", sep="\t"))
    return (
        pd.concat(results, ignore_index=True),
        pd.concat(overlaps, ignore_index=True),
        pd.concat(groups, ignore_index=True),
        pd.concat(geometry, ignore_index=True),
    )


def same_parameter_differences(results: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "dataset",
        "seed",
        "run_id",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "family",
        "normalization",
        "control_name",
        "control_value",
    ]
    values = ablation.RAW_METRICS + ablation.RELATIVE_METRICS
    reference = results[results["min_interactions"].eq(REFERENCE_THRESHOLD)][
        keys + values
    ]
    rows: list[pd.DataFrame] = []
    for threshold in MIN_INTERACTIONS[1:]:
        current = results[results["min_interactions"].eq(threshold)][keys + values]
        paired = reference.merge(
            current,
            on=keys,
            suffixes=("_min_0", f"_min_{threshold}"),
            validate="one_to_one",
        )
        paired["min_interactions"] = threshold
        for metric in values:
            paired[f"{metric}_difference_min_{threshold}_minus_0"] = (
                paired[f"{metric}_min_{threshold}"] - paired[f"{metric}_min_0"]
            )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def select_within_accuracy_budget(aggregate: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for keys, data in aggregate.groupby(["dataset", "min_interactions", "method"]):
        eligible = data[data["ndcg_loss_pct_mean"] <= ablation.NDCG_LOSS_LIMIT]
        for metric, label, _ in ablation.PLOT_METRICS:
            value_column = f"{metric}_mean"
            valid = eligible.dropna(subset=[value_column])
            if valid.empty:
                continue
            selected = valid.loc[valid[value_column].idxmax()]
            rows.append(
                {
                    "dataset": str(keys[0]),
                    "min_interactions": int(keys[1]),
                    "method": str(keys[2]),
                    "metric": metric,
                    "metric_label": label,
                    "control_name": str(selected["control_name"]),
                    "control_value": float(selected["control_value"]),
                    "ndcg_loss_pct_mean": float(selected["ndcg_loss_pct_mean"]),
                    "metric_value_mean": float(selected[value_column]),
                    "n_seeds": int(selected["n_seeds"]),
                }
            )
    return pd.DataFrame(rows)


def nearest_loss_row(data: pd.DataFrame, target: float) -> pd.Series | None:
    if data.empty:
        return None
    distances = (data["ndcg_loss_pct_mean"] - target).abs()
    index = distances.idxmin()
    if float(distances.loc[index]) > MAX_TARGET_DISTANCE:
        return None
    return data.loc[index]


def matched_ndcg_loss_pairs(aggregate: pd.DataFrame) -> pd.DataFrame:
    """Pair observed threshold/reference points at approximately equal nDCG loss."""
    rows: list[dict[str, float | int | str]] = []
    metric_columns = [metric for metric, _, _ in ablation.PLOT_METRICS]
    for (dataset, method), method_data in aggregate.groupby(["dataset", "method"]):
        for sign in (-1, 1):
            reference = method_data[
                method_data["min_interactions"].eq(REFERENCE_THRESHOLD)
                & (np.sign(method_data["control_value"]) == sign)
                & method_data["ndcg_loss_pct_mean"].between(
                    0.0, ablation.NDCG_LOSS_LIMIT
                )
            ]
            for threshold in MIN_INTERACTIONS[1:]:
                current = method_data[
                    method_data["min_interactions"].eq(threshold)
                    & (np.sign(method_data["control_value"]) == sign)
                    & method_data["ndcg_loss_pct_mean"].between(
                        0.0, ablation.NDCG_LOSS_LIMIT
                    )
                ]
                for target in LOSS_TARGETS:
                    reference_row = nearest_loss_row(reference, target)
                    current_row = nearest_loss_row(current, target)
                    if reference_row is None or current_row is None:
                        continue
                    loss_gap = abs(
                        float(
                            reference_row["ndcg_loss_pct_mean"]
                            - current_row["ndcg_loss_pct_mean"]
                        )
                    )
                    if loss_gap > MAX_PAIR_LOSS_GAP:
                        continue
                    row: dict[str, float | int | str] = {
                        "dataset": str(dataset),
                        "method": str(method),
                        "control_sign": sign,
                        "min_interactions": threshold,
                        "target_ndcg_loss_pct": target,
                        "reference_control": float(reference_row["control_value"]),
                        "threshold_control": float(current_row["control_value"]),
                        "reference_ndcg_loss_pct": float(
                            reference_row["ndcg_loss_pct_mean"]
                        ),
                        "threshold_ndcg_loss_pct": float(
                            current_row["ndcg_loss_pct_mean"]
                        ),
                        "loss_gap_pp": loss_gap,
                        "n_seeds": int(current_row["n_seeds"]),
                    }
                    for metric in metric_columns:
                        reference_value = float(reference_row[f"{metric}_mean"])
                        threshold_value = float(current_row[f"{metric}_mean"])
                        row[f"{metric}_reference"] = reference_value
                        row[f"{metric}_threshold"] = threshold_value
                        row[f"{metric}_difference_pp"] = (
                            threshold_value - reference_value
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def useful_overlap_summary(
    results: pd.DataFrame, overlaps: pd.DataFrame
) -> pd.DataFrame:
    keys = ["dataset", "seed", "run_id", "method", "control_value"]
    losses = results[keys + ["min_interactions", "ndcg_loss_pct"]]
    reference = losses[losses["min_interactions"].eq(REFERENCE_THRESHOLD)][
        keys + ["ndcg_loss_pct"]
    ].rename(columns={"ndcg_loss_pct": "reference_ndcg_loss_pct"})
    paired = losses.merge(reference, on=keys, validate="many_to_one")
    useful = paired[
        paired["ndcg_loss_pct"].between(0.0, ablation.NDCG_LOSS_LIMIT)
        & paired["reference_ndcg_loss_pct"].between(0.0, ablation.NDCG_LOSS_LIMIT)
        & paired["control_value"].ne(0.0)
    ]
    selected_overlaps = overlaps.merge(
        useful[keys + ["min_interactions"]],
        on=keys + ["min_interactions"],
        validate="one_to_one",
    )
    grouped = selected_overlaps.groupby(["dataset", "method", "min_interactions"])
    return grouped.agg(
        n_points=("control_value", "size"),
        intersection_at_10_mean=("intersection_at_10", "mean"),
        intersection_at_10_min=("intersection_at_10", "min"),
        jaccard_at_10_mean=("jaccard_at_10", "mean"),
        changed_users_pct_mean=("users_with_changed_set_pct", "mean"),
        mean_items_replaced=("mean_items_replaced", "mean"),
    ).reset_index()


def plot_group_retention(group_summary: pd.DataFrame, figures: Path) -> Path:
    data = group_summary[group_summary["dataset"].eq(PLOT_DATASET)].sort_values(
        "min_interactions"
    )
    n_seeds = int(data["n_seeds"].max())
    x = np.arange(len(data))
    labels = [str(int(value)) for value in data["min_interactions"]]
    width = 0.35
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))

    axes[0, 0].bar(
        x - width / 2,
        data["n_head_estimation_mean"],
        width,
        label="short-head",
        color="#475569",
    )
    axes[0, 0].bar(
        x + width / 2,
        data["n_tail_estimation_mean"],
        width,
        label="long-tail",
        color="#14b8a6",
    )
    axes[0, 0].set_ylabel("Items retained")
    axes[0, 0].set_title("Estimator group size", fontweight="bold")

    axes[0, 1].plot(
        x,
        data["head_retained_pct_mean"],
        marker="o",
        label="short-head",
        color="#475569",
    )
    axes[0, 1].plot(
        x,
        data["tail_retained_pct_mean"],
        marker="o",
        label="long-tail",
        color="#14b8a6",
    )
    axes[0, 1].set_ylabel("Original group retained (%)")
    axes[0, 1].set_title("Retention after filtering", fontweight="bold")

    axes[1, 0].plot(
        x,
        data["head_interaction_share_pct_mean"],
        marker="o",
        label="short-head",
        color="#475569",
    )
    axes[1, 0].plot(
        x,
        data["tail_interaction_share_pct_mean"],
        marker="o",
        label="long-tail",
        color="#14b8a6",
    )
    axes[1, 0].set_ylabel("Train interactions (%)")
    axes[1, 0].set_title("Interaction share represented", fontweight="bold")

    axes[1, 1].bar(x, data["compact_cluster_excluded_pct_mean"], color="#c2415d")
    axes[1, 1].set_ylabel("Compact cluster excluded (%)")
    axes[1, 1].set_title(
        f"Descriptive tail cluster, PC1 <= {COMPACT_CLUSTER_PC1_MAX}", fontweight="bold"
    )

    for ax in axes.flat:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Minimum train interactions")
        ax.grid(axis="y", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[1, 0].legend()
    fig.suptitle(
        "movielens_1m - minimum-interaction filter", fontsize=20, fontweight="bold"
    )
    fig.text(
        0.5,
        0.935,
        f"random_holdout, ratio=0.1; {ablation.seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.90])
    path = figures / "movielens_1m_group_retention.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_geometry(geometry_summary: pd.DataFrame, figures: Path) -> Path:
    data = geometry_summary[geometry_summary["dataset"].eq(PLOT_DATASET)].sort_values(
        "min_interactions"
    )
    n_seeds = int(data["n_seeds"].max())
    x = data["min_interactions"].to_numpy(float)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    panels = [
        (
            "raw_direction_angle_to_0_deg_mean",
            "Raw direction angle",
            "Angle from min=0 (degrees)",
        ),
        (
            "raw_vector_norm_ratio_to_0_mean",
            "Raw steering-vector magnitude",
            "Norm ratio to min=0",
        ),
        (
            "normalized_direction_angle_to_0_deg_mean",
            "Normalized direction angle",
            "Angle from min=0 (degrees)",
        ),
        (
            "angular_normalized_principal_angle_max_deg_to_0_mean",
            "Normalized angular plane",
            "Maximum principal angle (degrees)",
        ),
    ]
    for ax, (column, title, ylabel) in zip(axes.flat, panels, strict=True):
        ax.plot(x, data[column], marker="o", linewidth=2.2, color="#0f766e")
        if n_seeds > 1:
            std_column = column.removesuffix("_mean") + "_std"
            ax.errorbar(
                x,
                data[column],
                yerr=data[std_column].fillna(0),
                fmt="none",
                color="#0f766e",
                capsize=3,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Minimum train interactions")
        ax.set_ylabel(ylabel)
        ax.set_xticks(MIN_INTERACTIONS)
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 1].axhline(1.0, color="#64748b", linestyle="--", linewidth=1.1)
    fig.suptitle(
        "movielens_1m - direction and plane stability", fontsize=20, fontweight="bold"
    )
    fig.text(
        0.5,
        0.935,
        f"Compared with min_interactions=0; {ablation.seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.90])
    path = figures / "movielens_1m_geometry.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def annotate_controls(
    ax: plt.Axes,
    data: pd.DataFrame,
    family: str,
    y_column: str,
    threshold: int,
) -> None:
    # Curves are intentionally close; label one representative threshold to
    # keep parameter annotations from being printed on top of each other.
    if threshold != 20:
        return
    for _, row in data.iterrows():
        control = float(row["control_value"])
        x = float(row["ndcg_loss_pct_mean"])
        y = float(row[y_column])
        if round(control, 2) not in ablation.KEY_CONTROLS[family]:
            continue
        if abs(x) < 1.5 or not X_AXIS_VIEW[0] <= x <= X_AXIS_VIEW[1]:
            continue
        label = f"a={control:+.2f}" if family == "additive" else f"{control:+.0f} deg"
        ax.annotate(
            label,
            (x, y),
            xytext=(5, 7 if control > 0 else -13),
            textcoords="offset points",
            fontsize=7,
            color=THRESHOLD_COLORS[threshold],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1},
        )


def plot_metric(
    aggregate: pd.DataFrame,
    metric: str,
    label: str,
    suffix: str,
    figures: Path,
    dataset: str,
) -> Path:
    data = aggregate[aggregate["dataset"].eq(dataset)].copy()
    n_seeds = int(data["n_seeds"].max())
    y_column = f"{metric}_mean"
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), sharex=True)
    for ax, method in zip(axes.flat, ablation.PANEL_ORDER, strict=True):
        method_data = data[data["method"].eq(method)]
        family = str(ablation.METHODS[method]["family"])
        for threshold in MIN_INTERACTIONS:
            threshold_data = method_data[method_data["min_interactions"].eq(threshold)]
            for sign, (linestyle, marker, _) in ablation.SIGN_STYLES.items():
                branch = threshold_data[
                    (np.sign(threshold_data["control_value"]) == sign)
                    | threshold_data["control_value"].eq(0.0)
                ].sort_values("control_value")
                if branch.empty:
                    continue
                ax.plot(
                    branch["ndcg_loss_pct_mean"],
                    branch[y_column],
                    color=THRESHOLD_COLORS[threshold],
                    linestyle=linestyle,
                    marker=marker,
                    markersize=3.8,
                    linewidth=1.8,
                )
                annotate_controls(ax, branch, family, y_column, threshold)
        ax.axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.2)
        ax.axhline(0.0, color="#94a3b8", linewidth=1.0)
        ax.scatter([0], [0], color="#111827", s=40, zorder=5)
        ax.set_title(ablation.PANEL_TITLES[method], fontweight="bold")
        ax.set_xlim(*X_AXIS_VIEW)
        ax.set_xticks(X_AXIS_TICKS)
        y_limits = visible_y_limits(method_data, y_column)
        if y_limits:
            ax.set_ylim(*y_limits)
        ax.set_xlabel("nDCG@10 loss (%)")
        ax.set_ylabel(label)
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)

    threshold_handles = [
        Line2D(
            [0],
            [0],
            color=THRESHOLD_COLORS[t],
            linewidth=2.2,
            marker="o",
            label=f"{t}"
            + (" (reference: no filtering)" if t == REFERENCE_THRESHOLD else ""),
        )
        for t in MIN_INTERACTIONS
    ]
    branch_handles = [
        Line2D(
            [0],
            [0],
            color="#475569",
            linestyle="-",
            marker="o",
            label="positive: alpha/theta > 0 (circles)",
        ),
        Line2D(
            [0],
            [0],
            color="#475569",
            linestyle="--",
            marker="s",
            label="negative: alpha/theta < 0 (squares)",
        ),
    ]
    fig.legend(
        threshold_handles,
        [handle.get_label() for handle in threshold_handles],
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.31, 0.91),
        title="Minimum train interactions used to estimate the direction (color)",
    )
    fig.legend(
        branch_handles,
        [handle.get_label() for handle in branch_handles],
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.76, 0.91),
        title="Steering parameter sign (line and marker)",
    )
    fig.suptitle(f"{dataset} - {label}", fontsize=20, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.935,
        f"random_holdout, ratio=0.1; {ablation.seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.84])
    path = figures / f"{dataset}_{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_overlap(overlap_summary: pd.DataFrame, figures: Path, dataset: str) -> Path:
    data = overlap_summary[overlap_summary["dataset"].eq(dataset)].copy()
    n_seeds = int(data["n_seeds"].max())
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    for ax, method in zip(axes.flat, ablation.PANEL_ORDER, strict=True):
        method_data = data[data["method"].eq(method)]
        for threshold in MIN_INTERACTIONS[1:]:
            branch = method_data[
                method_data["min_interactions"].eq(threshold)
            ].sort_values("control_value")
            ax.plot(
                branch["control_value"],
                branch["intersection_at_10_mean"] * 100,
                color=THRESHOLD_COLORS[threshold],
                marker="o",
                markersize=3.8,
                linewidth=1.9,
                label=f"min={threshold} vs min=0",
            )
        ax.set_ylim(0, 102)
        ax.axvline(0, color="#94a3b8", linewidth=1)
        ax.set_title(ablation.PANEL_TITLES[method], fontweight="bold")
        ax.set_xlabel(str(ablation.METHODS[method]["control_name"]))
        ax.set_ylabel("Shared items in top-10 (%)")
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.91),
    )
    fig.suptitle(
        f"{dataset} - ranking overlap with min_interactions=0",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        f"random_holdout, ratio=0.1; {ablation.seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.87])
    path = figures / f"{dataset}_ranking_overlap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_readme(
    out_dir: Path,
    group_summary: pd.DataFrame,
    geometry_summary: pd.DataFrame,
    produced: list[Path],
) -> None:
    ml1m_groups = group_summary[group_summary["dataset"].eq(PLOT_DATASET)].sort_values(
        "min_interactions"
    )
    ml1m_geometry = geometry_summary[
        geometry_summary["dataset"].eq(PLOT_DATASET)
    ].sort_values("min_interactions")
    lines = [
        "# Minimum-interaction ablation",
        "",
        "This experiment filters only the cumulative-80 groups used to estimate steering centroids.",
        "Items remain in the catalog, steering application mask, and metric groups. BPR is not retrained.",
        "The angular residual PCA remains full-catalog; the threshold changes b1 through filtered centroids.",
        "",
        "## Outputs",
        "",
        "- `runs/*/results.tsv`: metrics for every method, parameter, and threshold;",
        "- `runs/*/group_stats.tsv`: retained estimator populations;",
        "- `runs/*/geometry.tsv`: directions and planes compared with threshold zero;",
        "- `runs/*/ranking_overlap.tsv`: top-10 overlap with threshold zero;",
        "- `aggregate_results.tsv`: mean/std only across matching dataset and split runs;",
        "- `same_parameter_differences.tsv`: paired threshold/reference controls;",
        "- `matched_ndcg_loss_pairs.tsv`: observed pairs at approximately equal nDCG loss;",
        "- `selected_configurations.tsv`: best observed points under 5% nDCG loss;",
        "- `figures/*.png`: static figures generated with matplotlib; metric and ranking-overlap plots cover both datasets.",
        "",
        "## MovieLens 1M snapshot",
        "",
    ]
    for _, row in ml1m_groups.iterrows():
        threshold = int(row["min_interactions"])
        geometry = ml1m_geometry[ml1m_geometry["min_interactions"].eq(threshold)].iloc[
            0
        ]
        lines.append(
            f"- min `{threshold}`: head `{row['n_head_estimation_mean']:.0f}`, "
            f"tail `{row['n_tail_estimation_mean']:.0f}`, raw direction angle "
            f"`{geometry['raw_direction_angle_to_0_deg_mean']:.3f} deg`, normalized angle "
            f"`{geometry['normalized_direction_angle_to_0_deg_mean']:.3f} deg`."
        )
    lines.extend(["", "## Figures", ""])
    lines.extend(f"- `{path.relative_to(out_dir)}`" for path in produced)
    lines.extend(["", "Group-retention and geometry figures remain MovieLens 1M-only."])
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_and_plot(out_dir: Path) -> None:
    results, overlaps, groups, geometry = load_run_outputs(out_dir)
    aggregate_results = ablation.aggregate_seed_statistics(
        results,
        [
            "dataset",
            "test_splitting_strategy",
            "test_splitting_ratio",
            "direction_group_strategy",
            "min_interactions",
            "method",
            "family",
            "normalization",
            "control_name",
            "control_value",
        ],
        ablation.RAW_METRICS + ablation.RELATIVE_METRICS,
    )
    aggregate_overlaps = ablation.aggregate_seed_statistics(
        overlaps,
        [
            "dataset",
            "min_interactions",
            "method",
            "family",
            "normalization",
            "control_name",
            "control_value",
        ],
        [
            "intersection_at_10",
            "jaccard_at_10",
            "set_identical_users_pct",
            "ranked_identical_users_pct",
            "users_with_changed_set_pct",
            "mean_items_replaced",
        ],
    )
    group_values = [
        column
        for column in groups.columns
        if column not in {"dataset", "seed", "run_id", "min_interactions"}
    ]
    group_summary = ablation.aggregate_seed_statistics(
        groups, ["dataset", "min_interactions"], group_values
    )
    geometry_values = [
        column
        for column in geometry.columns
        if column not in {"dataset", "seed", "run_id", "min_interactions"}
    ]
    geometry_summary = ablation.aggregate_seed_statistics(
        geometry, ["dataset", "min_interactions"], geometry_values
    )
    paired = same_parameter_differences(results)
    selected = select_within_accuracy_budget(aggregate_results)
    matched_loss = matched_ndcg_loss_pairs(aggregate_results)
    useful_overlap = useful_overlap_summary(results, overlaps)

    results.to_csv(out_dir / "all_run_results.tsv", sep="\t", index=False)
    aggregate_results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    overlaps.to_csv(out_dir / "ranking_overlap.tsv", sep="\t", index=False)
    aggregate_overlaps.to_csv(
        out_dir / "aggregate_ranking_overlap.tsv", sep="\t", index=False
    )
    groups.to_csv(out_dir / "group_stats.tsv", sep="\t", index=False)
    group_summary.to_csv(out_dir / "group_summary.tsv", sep="\t", index=False)
    geometry.to_csv(out_dir / "geometry.tsv", sep="\t", index=False)
    geometry_summary.to_csv(out_dir / "geometry_summary.tsv", sep="\t", index=False)
    paired.to_csv(out_dir / "same_parameter_differences.tsv", sep="\t", index=False)
    selected.to_csv(out_dir / "selected_configurations.tsv", sep="\t", index=False)
    matched_loss.to_csv(out_dir / "matched_ndcg_loss_pairs.tsv", sep="\t", index=False)
    useful_overlap.to_csv(out_dir / "useful_overlap_summary.tsv", sep="\t", index=False)

    base_plots.configure_matplotlib()
    sns.set_theme(style="whitegrid")
    figures = cleanup_static_figures(out_dir)
    produced = [
        plot_group_retention(group_summary, figures),
        plot_geometry(geometry_summary, figures),
    ]
    for dataset in METRIC_PLOT_DATASETS:
        for metric, label, suffix in ablation.PLOT_METRICS:
            produced.append(
                plot_metric(aggregate_results, metric, label, suffix, figures, dataset)
            )
        produced.append(plot_overlap(aggregate_overlaps, figures, dataset))
    write_readme(out_dir, group_summary, geometry_summary, produced)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_compute:
        for run in RANDOM_HOLDOUT_RUNS:
            run_one(run, args.out_dir)
    aggregate_and_plot(args.out_dir)
    print(f"Minimum-interaction ablation written to {args.out_dir}")


if __name__ == "__main__":
    main()
