#!/usr/bin/env python3
"""Compare cumulative and extreme item groups for steering estimation.

Purpose:
- isolate how the population used to estimate the popularity direction changes
  additive vectors and angular planes;
- keep the canonical cumulative-80 long-tail fixed for steering application and
  metric evaluation, so group definition is the only manipulated factor;
- reuse trained BPR checkpoints and perform no retraining.

The script stores aggregate ranking-overlap statistics instead of duplicating
large per-user recommendation TSV files for both estimation strategies.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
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
from scripts.plots import plot_steering_comparison as base_plots  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    RANDOM_HOLDOUT_RUNS,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_static_figures,
    run_paths,
    slug,
)

OUT_DIR = ROOT / "experiments/steering/direction_group_ablation"
STRATEGIES = ("cumulative_80", "extreme_10")
REFERENCE_STRATEGY = "cumulative_80"
EXTREME_STRATEGY = "extreme_10"
EXTREME_FRACTION = 0.10
NDCG_LOSS_LIMIT = 5.0

ALPHAS = [
    -1.00,
    -0.80,
    -0.60,
    -0.50,
    -0.40,
    -0.35,
    -0.30,
    -0.25,
    -0.20,
    -0.15,
    -0.10,
    -0.05,
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
    0.60,
    0.80,
    1.00,
]
DEGREES = [
    -180,
    -150,
    -120,
    -90,
    -60,
    -45,
    -30,
    -20,
    -15,
    -10,
    -5,
    0,
    5,
    10,
    15,
    20,
    30,
    45,
    60,
    90,
    120,
    150,
    180,
]

METHODS = {
    "additive_normalized": {
        "family": "additive",
        "normalization": "normalized",
        "control_name": "alpha",
        "controls": ALPHAS,
        "transform": "tail_only_additive_norm_preserve",
    },
    "angular_normalized": {
        "family": "angular",
        "normalization": "normalized",
        "control_name": "degree",
        "controls": DEGREES,
        "transform": "tail_only_angular_relative",
    },
    "additive_raw": {
        "family": "additive",
        "normalization": "raw",
        "control_name": "alpha",
        "controls": ALPHAS,
        "transform": "tail_only_additive",
    },
    "angular_raw": {
        "family": "angular",
        "normalization": "raw",
        "control_name": "degree",
        "controls": DEGREES,
        "transform": "tail_only_angular_relative_raw",
    },
}

RAW_METRICS = [
    "nDCG",
    "Recall",
    "APLT",
    "ARP",
    "ItemCoverage",
    "ShannonEntropy",
    "Gini",
    "PopREO",
]
RELATIVE_METRICS = [
    "ndcg_loss_pct",
    "recall_loss_pct",
    "aplt_gain_pct",
    "arp_reduction_pct",
    "coverage_gain_pct",
    "entropy_gain_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
]
PLOT_METRICS = [
    ("aplt_gain_pct", "APLT gain (%)", "aplt_gain"),
    ("coverage_gain_pct", "Coverage gain (%)", "coverage_gain"),
    ("arp_reduction_pct", "ARP reduction (%)", "arp_reduction"),
    ("gini_reduction_pct", "Gini reduction (%)", "gini_reduction"),
    ("popreo_reduction_pct", "PopREO reduction (%)", "popreo_reduction"),
]

STRATEGY_COLORS = {
    REFERENCE_STRATEGY: "#475569",
    EXTREME_STRATEGY: "#c2415d",
}
STRATEGY_LABELS = {
    REFERENCE_STRATEGY: "cumulative 80%",
    EXTREME_STRATEGY: "top/bottom 10%",
}
SIGN_STYLES = {
    -1: ("--", "s", "negative"),
    1: ("-", "o", "positive"),
}
PANEL_ORDER = [
    "additive_normalized",
    "angular_normalized",
    "additive_raw",
    "angular_raw",
]
PANEL_TITLES = {
    "additive_normalized": "Additive normalized",
    "angular_normalized": "Angular normalized",
    "additive_raw": "Additive raw",
    "angular_raw": "Angular raw",
}
KEY_CONTROLS = {
    "additive": {-1.0, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 1.0},
    "angular": {-180.0, -90.0, -60.0, -30.0, 30.0, 60.0, 90.0, 180.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the direction-group ablation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--skip-compute",
        action="store_true",
        help="Regenerate aggregates and plots from existing per-run TSV files.",
    )
    return parser.parse_args()


def safe_relative(new: float, baseline: float, increase_is_better: bool) -> float:
    if abs(baseline) <= steering.EPS:
        return float("nan")
    difference = new - baseline if increase_is_better else baseline - new
    return difference / baseline * 100.0


def add_relative_metrics(
    row: dict[str, float | int | str], baseline: dict[str, float]
) -> None:
    row["ndcg_loss_pct"] = safe_relative(float(row["nDCG"]), baseline["nDCG"], False)
    row["recall_loss_pct"] = safe_relative(
        float(row["Recall"]), baseline["Recall"], False
    )
    row["aplt_gain_pct"] = safe_relative(float(row["APLT"]), baseline["APLT"], True)
    row["arp_reduction_pct"] = safe_relative(float(row["ARP"]), baseline["ARP"], False)
    row["coverage_gain_pct"] = safe_relative(
        float(row["ItemCoverage"]), baseline["ItemCoverage"], True
    )
    row["entropy_gain_pct"] = safe_relative(
        float(row["ShannonEntropy"]), baseline["ShannonEntropy"], True
    )
    row["gini_reduction_pct"] = safe_relative(
        float(row["Gini"]), baseline["Gini"], False
    )
    row["popreo_reduction_pct"] = safe_relative(
        float(row["PopREO"]), baseline["PopREO"], False
    )


def membership_mask(indices: torch.Tensor, n_items: int) -> torch.Tensor:
    mask = torch.zeros(n_items, dtype=torch.bool)
    mask[indices] = True
    return mask


def group_statistics(
    run: dict[str, object],
    strategy: str,
    item_counts: torch.Tensor,
    estimation_head: torch.Tensor,
    estimation_tail: torch.Tensor,
    canonical_head: torch.Tensor,
    canonical_tail: torch.Tensor,
) -> dict[str, float | int | str]:
    n_items = int(item_counts.numel())
    total_interactions = float(item_counts.sum())
    canonical_head_mask = membership_mask(canonical_head, n_items)
    canonical_tail_mask = membership_mask(canonical_tail, n_items)

    row: dict[str, float | int | str] = {
        "dataset": str(run["dataset"]),
        "seed": int(run["seed"]),
        "run_id": str(run["run_id"]),
        "strategy": strategy,
        "min_interactions": 0,
        "n_items": n_items,
        "n_estimation_head": int(estimation_head.numel()),
        "n_estimation_tail": int(estimation_tail.numel()),
        "estimation_head_catalog_pct": float(estimation_head.numel() / n_items * 100),
        "estimation_tail_catalog_pct": float(estimation_tail.numel() / n_items * 100),
        "estimation_head_interaction_share_pct": float(
            item_counts[estimation_head].sum() / total_interactions * 100
        ),
        "estimation_tail_interaction_share_pct": float(
            item_counts[estimation_tail].sum() / total_interactions * 100
        ),
        "head_overlap_with_canonical_pct": float(
            canonical_head_mask[estimation_head].float().mean() * 100
        ),
        "tail_overlap_with_canonical_pct": float(
            canonical_tail_mask[estimation_tail].float().mean() * 100
        ),
        "n_application_tail": int(canonical_tail.numel()),
        "n_evaluation_head": int(canonical_head.numel()),
        "n_evaluation_tail": int(canonical_tail.numel()),
    }
    for name, indices in (("head", estimation_head), ("tail", estimation_tail)):
        values = item_counts[indices]
        row[f"{name}_interactions_min"] = float(values.min())
        row[f"{name}_interactions_mean"] = float(values.mean())
        row[f"{name}_interactions_median"] = float(values.median())
        row[f"{name}_interactions_max"] = float(values.max())
        row[f"{name}_zero_interaction_items"] = int((values == 0).sum())
    return row


def principal_plane_comparison(
    plane_a: dict[str, torch.Tensor | float | str],
    plane_b: dict[str, torch.Tensor | float | str],
) -> dict[str, float]:
    basis_a = torch.stack([plane_a["b1"], plane_a["b2"]], dim=1)
    basis_b = torch.stack([plane_b["b1"], plane_b["b2"]], dim=1)
    singular_values = torch.linalg.svdvals(basis_a.T @ basis_b).clamp(0.0, 1.0)
    angles = torch.rad2deg(torch.acos(singular_values)).sort().values
    projector_distance = torch.linalg.matrix_norm(
        basis_a @ basis_a.T - basis_b @ basis_b.T
    )
    return {
        "b1_cosine": float(torch.dot(plane_a["b1"], plane_b["b1"])),
        "b1_angle_deg": float(
            torch.rad2deg(
                torch.acos(torch.dot(plane_a["b1"], plane_b["b1"]).clamp(-1.0, 1.0))
            )
        ),
        "b2_abs_cosine": abs(float(torch.dot(plane_a["b2"], plane_b["b2"]))),
        "principal_angle_min_deg": float(angles[0]),
        "principal_angle_max_deg": float(angles[-1]),
        "projector_frobenius_distance": float(projector_distance),
    }


def compute_geometry(
    run: dict[str, object],
    item_embeddings: torch.Tensor,
    groups: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[dict[str, float | int | str], dict[str, dict[str, object]]]:
    normalized_items = steering.normalize_rows(item_embeddings)
    prepared: dict[str, dict[str, object]] = {}

    for strategy, (head, tail) in groups.items():
        raw_contrast = item_embeddings[head].mean(0) - item_embeddings[tail].mean(0)
        normalized_contrast = normalized_items[head].mean(0) - normalized_items[
            tail
        ].mean(0)
        prepared[strategy] = {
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

    current = prepared[REFERENCE_STRATEGY]
    extreme = prepared[EXTREME_STRATEGY]
    raw_cosine = float(
        torch.dot(
            steering.normalize_vector(current["raw_contrast"]),
            steering.normalize_vector(extreme["raw_contrast"]),
        )
    )
    normalized_cosine = float(
        torch.dot(current["normalized_direction"], extreme["normalized_direction"])
    )
    raw_plane = principal_plane_comparison(current["raw_plane"], extreme["raw_plane"])
    normalized_plane = principal_plane_comparison(
        current["normalized_plane"], extreme["normalized_plane"]
    )

    row: dict[str, float | int | str] = {
        "dataset": str(run["dataset"]),
        "seed": int(run["seed"]),
        "run_id": str(run["run_id"]),
        "raw_vector_norm_cumulative_80": float(current["raw_contrast"].norm()),
        "raw_vector_norm_extreme_10": float(extreme["raw_contrast"].norm()),
        "raw_vector_norm_ratio_extreme_over_current": float(
            extreme["raw_contrast"].norm() / current["raw_contrast"].norm()
        ),
        "raw_direction_cosine": raw_cosine,
        "raw_direction_angle_deg": float(
            torch.rad2deg(torch.acos(torch.tensor(raw_cosine).clamp(-1.0, 1.0)))
        ),
        "normalized_contrast_norm_cumulative_80": float(
            current["normalized_contrast"].norm()
        ),
        "normalized_contrast_norm_extreme_10": float(
            extreme["normalized_contrast"].norm()
        ),
        "normalized_contrast_norm_ratio_extreme_over_current": float(
            extreme["normalized_contrast"].norm()
            / current["normalized_contrast"].norm()
        ),
        "normalized_direction_cosine": normalized_cosine,
        "normalized_direction_angle_deg": float(
            torch.rad2deg(torch.acos(torch.tensor(normalized_cosine).clamp(-1.0, 1.0)))
        ),
    }
    for prefix, comparison in (
        ("angular_raw", raw_plane),
        ("angular_normalized", normalized_plane),
    ):
        for name, value in comparison.items():
            row[f"{prefix}_{name}"] = value
    return row, prepared


def topk_and_metrics(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    train_mask: torch.Tensor,
    valid_users: torch.Tensor,
    target: torch.Tensor,
    item_counts: torch.Tensor,
    canonical_head: torch.Tensor,
    canonical_tail: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    scores = user_embeddings @ item_embeddings.T
    scores.masked_fill_(train_mask, float("-inf"))
    topk_all = torch.topk(scores, steering.K, dim=1).indices
    topk = topk_all[valid_users]
    metrics = steering.evaluate_topk(
        topk_indices=topk,
        target=target,
        item_counts=item_counts,
        short_head=canonical_head,
        long_tail=canonical_tail,
        n_users=user_embeddings.shape[0],
        n_items=item_embeddings.shape[0],
    )
    return topk, metrics


def ranking_overlap(left: torch.Tensor, right: torch.Tensor) -> dict[str, float | int]:
    matches = left.unsqueeze(2).eq(right.unsqueeze(1))
    intersection = matches.any(dim=2).sum(dim=1).float()
    set_identical = intersection.eq(float(steering.K))
    ranked_identical = left.eq(right).all(dim=1)
    return {
        "intersection_at_10": float((intersection / steering.K).mean()),
        "jaccard_at_10": float((intersection / (2 * steering.K - intersection)).mean()),
        "set_identical_users_pct": float(set_identical.float().mean() * 100),
        "ranked_identical_users_pct": float(ranked_identical.float().mean() * 100),
        "users_with_changed_set_pct": float((~set_identical).float().mean() * 100),
        "mean_items_replaced": float((steering.K - intersection).mean()),
        "n_users": int(left.shape[0]),
    }


def steered_embeddings(
    method: str,
    control: float,
    item_embeddings: torch.Tensor,
    application_tail: torch.Tensor,
    prepared: dict[str, object],
) -> torch.Tensor:
    spec = METHODS[method]
    transform = str(spec["transform"])
    if spec["family"] == "additive":
        weights = torch.zeros(
            (item_embeddings.shape[0], 1), dtype=item_embeddings.dtype
        )
        weights[application_tail] = 1.0
        vector_key = (
            "normalized_direction"
            if spec["normalization"] == "normalized"
            else "raw_direction"
        )
        return steering.apply_additive_transform(
            item_embeddings=item_embeddings,
            alpha=control,
            item_weights=weights,
            steering_vector=prepared[vector_key],
            transform_name=transform,
        )

    plane_key = (
        "normalized_plane" if spec["normalization"] == "normalized" else "raw_plane"
    )
    plane = prepared[plane_key]
    result, _ = steering.apply_angular_transform(
        item_embeddings=item_embeddings,
        degree=control,
        b1=plane["b1"],
        b2=plane["b2"],
        transform_name=transform,
        long_tail=application_tail,
    )
    return result


def validate_zero_control(
    method: str,
    strategy_topk: dict[str, torch.Tensor],
    strategy_metrics: dict[str, dict[str, float]],
    baseline_topk: torch.Tensor,
    baseline_metrics: dict[str, float],
) -> None:
    for strategy in STRATEGIES:
        if not torch.equal(strategy_topk[strategy], baseline_topk):
            raise AssertionError(f"Zero-control ranking mismatch: {method}, {strategy}")
        for metric in RAW_METRICS:
            if (
                abs(strategy_metrics[strategy][metric] - baseline_metrics[metric])
                > 1e-9
            ):
                raise AssertionError(
                    f"Zero-control metric mismatch: {method}, {strategy}, {metric}"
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
        strategy: steering.compute_direction_estimation_groups(
            item_counts,
            strategy,
            pop_ratio=steering.POP_RATIO,
            extreme_fraction=EXTREME_FRACTION,
        )
        for strategy in STRATEGIES
    }
    group_rows = [
        group_statistics(
            run,
            strategy,
            item_counts,
            *groups[strategy],
            canonical_head,
            canonical_tail,
        )
        for strategy in STRATEGIES
    ]
    geometry_row, prepared = compute_geometry(run, item_embeddings, groups)

    baseline_topk, baseline_metrics = topk_and_metrics(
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
    for method, spec in METHODS.items():
        print(f"[{run_id}] {method}", flush=True)
        for control in spec["controls"]:
            strategy_topk: dict[str, torch.Tensor] = {}
            strategy_metrics: dict[str, dict[str, float]] = {}
            for strategy in STRATEGIES:
                modified = steered_embeddings(
                    method,
                    float(control),
                    item_embeddings,
                    canonical_tail,
                    prepared[strategy],
                )
                topk, metrics = topk_and_metrics(
                    user_embeddings,
                    modified,
                    train_mask,
                    valid_users,
                    target,
                    item_counts,
                    canonical_head,
                    canonical_tail,
                )
                strategy_topk[strategy] = topk
                strategy_metrics[strategy] = metrics
                estimation_head, estimation_tail = groups[strategy]
                row: dict[str, float | int | str] = {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "test_splitting_strategy": str(run["split"]),
                    "test_splitting_ratio": float(run["ratio"]),
                    "direction_group_strategy": strategy,
                    "min_interactions": 0,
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
                add_relative_metrics(row, baseline_metrics)
                result_rows.append(row)

            if abs(float(control)) <= steering.EPS:
                validate_zero_control(
                    method,
                    strategy_topk,
                    strategy_metrics,
                    baseline_topk,
                    baseline_metrics,
                )
            overlap = ranking_overlap(
                strategy_topk[REFERENCE_STRATEGY], strategy_topk[EXTREME_STRATEGY]
            )
            overlap_rows.append(
                {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "method": method,
                    "family": str(spec["family"]),
                    "normalization": str(spec["normalization"]),
                    "control_name": str(spec["control_name"]),
                    "control_value": float(control),
                    **overlap,
                }
            )

    results = pd.DataFrame(result_rows)
    overlaps = pd.DataFrame(overlap_rows)
    if results.duplicated(
        ["direction_group_strategy", "method", "control_value"]
    ).any():
        raise AssertionError(f"Duplicate configurations in {run_id}")
    expected = 2 * sum(len(spec["controls"]) for spec in METHODS.values())
    if len(results) != expected:
        raise AssertionError(
            f"Expected {expected} result rows in {run_id}, found {len(results)}"
        )

    results.to_csv(run_dir / "results.tsv", sep="\t", index=False)
    overlaps.to_csv(run_dir / "ranking_overlap.tsv", sep="\t", index=False)
    pd.DataFrame(group_rows).to_csv(run_dir / "group_stats.tsv", sep="\t", index=False)
    pd.DataFrame([geometry_row]).to_csv(run_dir / "geometry.tsv", sep="\t", index=False)
    metadata = {
        "purpose": "Direction-estimation group ablation without BPR retraining.",
        "dataset": str(run["dataset"]),
        "seed": int(run["seed"]),
        "run_id": run_id,
        "checkpoint": str(checkpoint_path),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "direction_group_strategies": list(STRATEGIES),
        "extreme_fraction": EXTREME_FRACTION,
        "min_interactions": 0,
        "application_group": "canonical cumulative_80 long-tail",
        "evaluation_groups": "canonical cumulative_80 short-head/long-tail",
        "alphas": ALPHAS,
        "degrees": DEGREES,
        "top_k": steering.K,
        "n_users": n_users,
        "n_items": n_items,
        "n_valid_users": int(valid_users.numel()),
        "n_application_tail": int(canonical_tail.numel()),
        "sanity_checks": {
            "all_zero_controls_match_bpr_metrics": True,
            "all_zero_controls_match_bpr_rankings": True,
            "unique_method_parameter_rows": True,
            "recommendations_per_user": steering.K,
        },
        "ranking_storage": (
            "Per-user recommendations are not duplicated on disk; paired overlap statistics "
            "are computed directly from the two top-10 tensors."
        ),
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


def aggregate_seed_statistics(
    data: pd.DataFrame,
    group_columns: list[str],
    value_columns: Iterable[str],
) -> pd.DataFrame:
    value_columns = list(value_columns)
    grouped = data.groupby(group_columns, dropna=False)
    aggregate = grouped[value_columns].agg(["mean", "std"])
    aggregate.columns = [f"{column}_{stat}" for column, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    counts = grouped["seed"].nunique().reset_index(name="n_seeds")
    return aggregate.merge(counts, on=group_columns, validate="one_to_one")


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
    current = results[results["direction_group_strategy"].eq(REFERENCE_STRATEGY)][
        keys + RAW_METRICS + RELATIVE_METRICS
    ]
    extreme = results[results["direction_group_strategy"].eq(EXTREME_STRATEGY)][
        keys + RAW_METRICS + RELATIVE_METRICS
    ]
    paired = current.merge(
        extreme,
        on=keys,
        suffixes=("_cumulative_80", "_extreme_10"),
        validate="one_to_one",
    )
    for metric in RAW_METRICS + RELATIVE_METRICS:
        paired[f"{metric}_difference_extreme_minus_current"] = (
            paired[f"{metric}_extreme_10"] - paired[f"{metric}_cumulative_80"]
        )
    return paired


def select_within_accuracy_budget(aggregate: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for keys, data in aggregate.groupby(
        ["dataset", "direction_group_strategy", "method"], dropna=False
    ):
        eligible = data[data["ndcg_loss_pct_mean"] <= NDCG_LOSS_LIMIT]
        for metric, label, _ in PLOT_METRICS:
            value_column = f"{metric}_mean"
            valid = eligible.dropna(subset=[value_column])
            if valid.empty:
                continue
            selected = valid.loc[valid[value_column].idxmax()]
            rows.append(
                {
                    "dataset": str(keys[0]),
                    "direction_group_strategy": str(keys[1]),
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


def compare_selected_strategies(selected: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "method", "metric", "metric_label", "control_name"]
    current = selected[selected["direction_group_strategy"].eq(REFERENCE_STRATEGY)][
        keys + ["control_value", "ndcg_loss_pct_mean", "metric_value_mean", "n_seeds"]
    ]
    extreme = selected[selected["direction_group_strategy"].eq(EXTREME_STRATEGY)][
        keys + ["control_value", "ndcg_loss_pct_mean", "metric_value_mean", "n_seeds"]
    ]
    comparison = current.merge(
        extreme,
        on=keys,
        suffixes=("_cumulative_80", "_extreme_10"),
        validate="one_to_one",
    )
    comparison["metric_difference_extreme_minus_current_pp"] = (
        comparison["metric_value_mean_extreme_10"]
        - comparison["metric_value_mean_cumulative_80"]
    )
    comparison["ndcg_loss_difference_extreme_minus_current_pp"] = (
        comparison["ndcg_loss_pct_mean_extreme_10"]
        - comparison["ndcg_loss_pct_mean_cumulative_80"]
    )
    return comparison


def summarize_useful_overlap(
    results: pd.DataFrame, overlaps: pd.DataFrame
) -> pd.DataFrame:
    loss = results.pivot_table(
        index=["dataset", "seed", "run_id", "method", "control_value"],
        columns="direction_group_strategy",
        values="ndcg_loss_pct",
    ).reset_index()
    useful = loss[
        loss[REFERENCE_STRATEGY].between(0.0, NDCG_LOSS_LIMIT)
        & loss[EXTREME_STRATEGY].between(0.0, NDCG_LOSS_LIMIT)
        & loss["control_value"].ne(0.0)
    ]
    paired = overlaps.merge(
        useful[["run_id", "method", "control_value"]],
        on=["run_id", "method", "control_value"],
        validate="one_to_one",
    )
    if paired.empty:
        return paired
    grouped = paired.groupby(["dataset", "method"], dropna=False)
    summary = grouped.agg(
        n_points=("control_value", "size"),
        intersection_at_10_mean=("intersection_at_10", "mean"),
        intersection_at_10_min=("intersection_at_10", "min"),
        jaccard_at_10_mean=("jaccard_at_10", "mean"),
        changed_users_pct_mean=("users_with_changed_set_pct", "mean"),
        mean_items_replaced=("mean_items_replaced", "mean"),
    ).reset_index()
    return summary


def seed_label(n_seeds: int) -> str:
    return f"mean/std over {n_seeds} seeds" if n_seeds > 1 else "single seed"


def dataset_slug(dataset: str) -> str:
    return slug(dataset)


def plot_group_composition(
    group_summary: pd.DataFrame, dataset: str, figures: Path
) -> Path:
    data = group_summary[group_summary["dataset"].eq(dataset)].copy()
    n_seeds = int(data["n_seeds"].max())
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    labels = [STRATEGY_LABELS[str(value)] for value in data["strategy"]]
    x = np.arange(len(data))
    width = 0.34
    count_error = data["n_estimation_head_std"].fillna(0) if n_seeds > 1 else None
    tail_count_error = data["n_estimation_tail_std"].fillna(0) if n_seeds > 1 else None
    head_bars = axes[0].bar(
        x - width / 2,
        data["n_estimation_head_mean"],
        width,
        yerr=count_error,
        capsize=3,
        label="estimation head",
        color="#475569",
    )
    tail_bars = axes[0].bar(
        x + width / 2,
        data["n_estimation_tail_mean"],
        width,
        yerr=tail_count_error,
        capsize=3,
        label="estimation tail",
        color="#14b8a6",
    )
    axes[0].bar_label(head_bars, fmt="%.0f", padding=3, fontsize=9)
    axes[0].bar_label(tail_bars, fmt="%.0f", padding=3, fontsize=9)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Number of items")
    axes[0].set_title("Estimator group sizes", fontweight="bold")
    axes[0].legend()

    head_share_bars = axes[1].bar(
        x - width / 2,
        data["estimation_head_interaction_share_pct_mean"],
        width,
        yerr=data["estimation_head_interaction_share_pct_std"].fillna(0)
        if n_seeds > 1
        else None,
        capsize=3,
        label="estimation head",
        color="#475569",
    )
    tail_share_bars = axes[1].bar(
        x + width / 2,
        data["estimation_tail_interaction_share_pct_mean"],
        width,
        yerr=data["estimation_tail_interaction_share_pct_std"].fillna(0)
        if n_seeds > 1
        else None,
        capsize=3,
        label="estimation tail",
        color="#14b8a6",
    )
    axes[1].bar_label(head_share_bars, fmt="%.2f%%", padding=3, fontsize=9)
    axes[1].bar_label(tail_share_bars, fmt="%.2f%%", padding=3, fontsize=9)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Train interactions (%)")
    axes[1].set_title("Interaction share", fontweight="bold")
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"{dataset} - direction-estimation groups", fontsize=18, fontweight="bold"
    )
    fig.text(
        0.5,
        0.91,
        f"random_holdout, ratio=0.1; {seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = figures / f"{dataset_slug(dataset)}_group_composition.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_geometry(geometry_summary: pd.DataFrame, dataset: str, figures: Path) -> Path:
    row = geometry_summary[geometry_summary["dataset"].eq(dataset)].iloc[0]
    n_seeds = int(row["n_seeds"])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    labels = ["raw", "normalized"]
    direction_angles = [
        row["raw_direction_angle_deg_mean"],
        row["normalized_direction_angle_deg_mean"],
    ]
    plane_angles = [
        row["angular_raw_principal_angle_max_deg_mean"],
        row["angular_normalized_principal_angle_max_deg_mean"],
    ]
    norm_ratios = [
        row["raw_vector_norm_ratio_extreme_over_current_mean"],
        row["normalized_contrast_norm_ratio_extreme_over_current_mean"],
    ]
    direction_error = [
        row["raw_direction_angle_deg_std"] if n_seeds > 1 else 0,
        row["normalized_direction_angle_deg_std"] if n_seeds > 1 else 0,
    ]
    plane_error = [
        row["angular_raw_principal_angle_max_deg_std"] if n_seeds > 1 else 0,
        row["angular_normalized_principal_angle_max_deg_std"] if n_seeds > 1 else 0,
    ]
    norm_error = [
        row["raw_vector_norm_ratio_extreme_over_current_std"] if n_seeds > 1 else 0,
        row["normalized_contrast_norm_ratio_extreme_over_current_std"]
        if n_seeds > 1
        else 0,
    ]
    axes[0].bar(
        labels,
        direction_angles,
        yerr=direction_error,
        capsize=3,
        color=["#0f766e", "#2dd4bf"],
    )
    axes[0].set_ylabel("Angle (degrees)")
    axes[0].set_title("Additive direction angle", fontweight="bold")
    axes[1].bar(
        labels, plane_angles, yerr=plane_error, capsize=3, color=["#1d4ed8", "#60a5fa"]
    )
    axes[1].set_ylabel("Maximum principal angle (degrees)")
    axes[1].set_title("Angular plane difference", fontweight="bold")
    axes[2].bar(
        labels, norm_ratios, yerr=norm_error, capsize=3, color=["#c2415d", "#fb7185"]
    )
    axes[2].axhline(1.0, color="#64748b", linestyle="--", linewidth=1.2)
    axes[2].set_ylabel("Extreme/current norm ratio")
    axes[2].set_title("Steering-vector magnitude", fontweight="bold")
    for ax in axes:
        ax.grid(axis="y", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"{dataset} - direction geometry", fontsize=18, fontweight="bold", y=0.99
    )
    fig.text(
        0.5,
        0.885,
        f"random_holdout, ratio=0.1; {seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.80])
    path = figures / f"{dataset_slug(dataset)}_geometry.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def annotate_controls(
    ax: plt.Axes, data: pd.DataFrame, family: str, y_column: str
) -> None:
    keys = KEY_CONTROLS[family]
    for _, row in data.iterrows():
        control = float(row["control_value"])
        x = float(row["ndcg_loss_pct_mean"])
        y = float(row[y_column])
        if round(control, 2) not in keys or not X_AXIS_VIEW[0] <= x <= X_AXIS_VIEW[1]:
            continue
        if abs(x) < 1.5:
            continue
        label = f"a={control:+.2f}" if family == "additive" else f"{control:+.0f} deg"
        ax.annotate(
            label,
            (x, y),
            xytext=(5, 7 if control > 0 else -13),
            textcoords="offset points",
            fontsize=7,
            color=STRATEGY_COLORS[EXTREME_STRATEGY],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1},
        )


def plot_metric(
    aggregate: pd.DataFrame,
    dataset: str,
    metric: str,
    label: str,
    suffix: str,
    figures: Path,
) -> Path:
    data = aggregate[aggregate["dataset"].eq(dataset)].copy()
    n_seeds = int(data["n_seeds"].max())
    y_column = f"{metric}_mean"
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), sharex=True)
    for ax, method in zip(axes.flat, PANEL_ORDER, strict=True):
        method_data = data[data["method"].eq(method)]
        family = str(METHODS[method]["family"])
        for strategy in STRATEGIES:
            strategy_data = method_data[
                method_data["direction_group_strategy"].eq(strategy)
            ]
            for sign, (linestyle, marker, sign_label) in SIGN_STYLES.items():
                branch = strategy_data[
                    (np.sign(strategy_data["control_value"]) == sign)
                    | strategy_data["control_value"].eq(0.0)
                ].sort_values("control_value")
                if branch.empty:
                    continue
                ax.plot(
                    branch["ndcg_loss_pct_mean"],
                    branch[y_column],
                    color=STRATEGY_COLORS[strategy],
                    linestyle=linestyle,
                    marker=marker,
                    markersize=4.2,
                    linewidth=2.0,
                    label=f"{STRATEGY_LABELS[strategy]}, {sign_label}",
                )
                if n_seeds > 1:
                    ax.errorbar(
                        branch["ndcg_loss_pct_mean"],
                        branch[y_column],
                        xerr=branch["ndcg_loss_pct_std"].fillna(0),
                        yerr=branch[f"{metric}_std"].fillna(0),
                        fmt="none",
                        ecolor=STRATEGY_COLORS[strategy],
                        elinewidth=0.7,
                        capsize=1.5,
                        alpha=0.24,
                    )
                if strategy == EXTREME_STRATEGY:
                    annotate_controls(ax, branch, family, y_column)
        ax.axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.2)
        ax.axhline(0.0, color="#94a3b8", linewidth=1.0)
        ax.scatter([0], [0], color="#111827", s=42, zorder=5)
        ax.set_title(PANEL_TITLES[method], fontweight="bold")
        ax.set_xlim(*X_AXIS_VIEW)
        ax.set_xticks(X_AXIS_TICKS)
        ax.set_xlabel("nDCG@10 loss (%)")
        ax.set_ylabel(label)
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.91),
    )
    fig.suptitle(f"{dataset} - {label}", fontsize=20, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.935,
        f"random_holdout, ratio=0.1; {seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.87])
    path = figures / f"{dataset_slug(dataset)}_{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_overlap(overlap_summary: pd.DataFrame, dataset: str, figures: Path) -> Path:
    data = overlap_summary[overlap_summary["dataset"].eq(dataset)].copy()
    n_seeds = int(data["n_seeds"].max())
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    for ax, method in zip(axes.flat, PANEL_ORDER, strict=True):
        method_data = data[data["method"].eq(method)].sort_values("control_value")
        ax.plot(
            method_data["control_value"],
            method_data["intersection_at_10_mean"] * 100,
            color="#7c3aed",
            marker="o",
            markersize=4,
            linewidth=2,
        )
        if n_seeds > 1 and method_data["intersection_at_10_std"].notna().any():
            mean = method_data["intersection_at_10_mean"].to_numpy(float) * 100
            std = method_data["intersection_at_10_std"].fillna(0).to_numpy(float) * 100
            x = method_data["control_value"].to_numpy(float)
            ax.fill_between(x, mean - std, mean + std, color="#c4b5fd", alpha=0.35)
        ax.axvline(0, color="#94a3b8", linewidth=1)
        ax.set_ylim(0, 102)
        ax.set_title(PANEL_TITLES[method], fontweight="bold")
        ax.set_xlabel(str(METHODS[method]["control_name"]))
        ax.set_ylabel("Shared items in top-10 (%)")
        ax.grid(True, color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"{dataset} - ranking overlap between group definitions",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.93,
        f"random_holdout, ratio=0.1; {seed_label(n_seeds)}.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.89])
    path = figures / f"{dataset_slug(dataset)}_ranking_overlap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_readme(
    out_dir: Path,
    geometry: pd.DataFrame,
    selected: pd.DataFrame,
    produced: list[Path],
) -> None:
    lines = [
        "# Direction-group ablation",
        "",
        "This experiment compares `cumulative_80` with `extreme_10` only for estimating steering directions and angular planes.",
        "The application mask and metric groups remain the canonical cumulative-80 partition. No BPR model is retrained.",
        "",
        "## Outputs",
        "",
        "- `runs/*/results.tsv`: metrics for every method, parameter and estimation strategy;",
        "- `runs/*/ranking_overlap.tsv`: paired top-10 overlap without duplicated recommendation dumps;",
        "- `group_stats.tsv`: estimator-group composition;",
        "- `geometry.tsv`: vector and plane comparisons;",
        "- `aggregate_results.tsv`: mean/std only across matching dataset/split runs;",
        "- `selected_configurations.tsv`: best observed point per metric under 5% nDCG loss;",
        "- `selected_strategy_comparison.tsv`: direct comparison of those selected points;",
        "- `useful_overlap_summary.tsv`: ranking overlap where both strategies stay within the accuracy budget;",
        "- `figures/*.png`: static plots generated with matplotlib.",
        "",
        "## Geometry snapshot",
        "",
    ]
    for _, row in geometry.iterrows():
        lines.append(
            f"- `{row['dataset']}`, seed `{int(row['seed'])}`: raw direction angle "
            f"`{row['raw_direction_angle_deg']:.3f} deg`, normalized direction angle "
            f"`{row['normalized_direction_angle_deg']:.3f} deg`, maximum normalized-plane angle "
            f"`{row['angular_normalized_principal_angle_max_deg']:.3f} deg`."
        )
    lines.extend(["", "## Figures", ""])
    lines.extend(f"- `{path.relative_to(out_dir)}`" for path in produced)
    lines.extend(
        [
            "",
            "## Interpretation rule",
            "",
            "A strategy is not declared globally best from one scalar score. Compare Pareto trade-offs and the best observed configuration for each beyond-accuracy metric under `nDCG@10 loss <= 5%`.",
            "",
            f"Selected rows stored: `{len(selected)}`.",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_and_plot(out_dir: Path) -> None:
    results, overlaps, groups, geometry = load_run_outputs(out_dir)
    aggregate_results = aggregate_seed_statistics(
        results,
        [
            "dataset",
            "test_splitting_strategy",
            "test_splitting_ratio",
            "direction_group_strategy",
            "method",
            "family",
            "normalization",
            "control_name",
            "control_value",
        ],
        RAW_METRICS + RELATIVE_METRICS,
    )
    aggregate_overlaps = aggregate_seed_statistics(
        overlaps,
        [
            "dataset",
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
    group_summary = aggregate_seed_statistics(
        groups,
        ["dataset", "strategy"],
        [
            "n_estimation_head",
            "n_estimation_tail",
            "estimation_head_catalog_pct",
            "estimation_tail_catalog_pct",
            "estimation_head_interaction_share_pct",
            "estimation_tail_interaction_share_pct",
            "head_overlap_with_canonical_pct",
            "tail_overlap_with_canonical_pct",
            "head_interactions_mean",
            "head_interactions_median",
            "tail_interactions_mean",
            "tail_interactions_median",
        ],
    )
    geometry_values = [
        column
        for column in geometry.columns
        if column not in {"dataset", "seed", "run_id"}
    ]
    geometry_summary = aggregate_seed_statistics(geometry, ["dataset"], geometry_values)
    paired = same_parameter_differences(results)
    selected = select_within_accuracy_budget(aggregate_results)
    selected_comparison = compare_selected_strategies(selected)
    useful_overlap = summarize_useful_overlap(results, overlaps)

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
    selected_comparison.to_csv(
        out_dir / "selected_strategy_comparison.tsv", sep="\t", index=False
    )
    useful_overlap.to_csv(out_dir / "useful_overlap_summary.tsv", sep="\t", index=False)

    base_plots.configure_matplotlib()
    sns.set_theme(style="whitegrid")
    figures = cleanup_static_figures(out_dir)
    produced: list[Path] = []
    for dataset in aggregate_results["dataset"].drop_duplicates():
        produced.append(plot_group_composition(group_summary, str(dataset), figures))
        produced.append(plot_geometry(geometry_summary, str(dataset), figures))
        for metric, label, suffix in PLOT_METRICS:
            produced.append(
                plot_metric(
                    aggregate_results, str(dataset), metric, label, suffix, figures
                )
            )
        produced.append(plot_overlap(aggregate_overlaps, str(dataset), figures))
    write_readme(out_dir, geometry, selected, produced)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_compute:
        for run in RANDOM_HOLDOUT_RUNS:
            run_one(run, args.out_dir)
    aggregate_and_plot(args.out_dir)
    print(f"Direction-group ablation written to {args.out_dir}")


if __name__ == "__main__":
    main()
