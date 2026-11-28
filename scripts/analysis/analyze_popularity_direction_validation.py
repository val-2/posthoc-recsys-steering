#!/usr/bin/env python3
"""Validate the head-tail direction on items excluded from its estimation.

The analysis asks whether the normalized head-minus-tail direction ``b``
contains a continuous popularity signal or mostly separates the two groups
used to construct it. BPR checkpoints are reused without retraining and no
ranking or steering transformation is computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering.item_steering_mvp import compute_head_tail, load_split  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    RANDOM_HOLDOUT_RUNS,
    cleanup_static_figures,
    run_paths,
)

DEFAULT_OUT_DIR = ROOT / "experiments/analysis/popularity_direction_validation"
N_REPEATS = 30
HOLDOUT_RATIO = 0.20
EPS = 1e-12

COORDINATE_LABELS = {
    "raw": r"Original embeddings: $q_i^\top b$",
    "angular": r"Normalized embeddings (angular): $\hat q_i^\top b$",
}
SCOPE_LABELS = {
    "global": "All validation items",
    "short_head": "short-head",
    "long_tail": "long-tail",
    "within_group": "Group averages removed",
}
RUN_LABELS = {
    "movielens_100k_seed_42": "ML-100K seed 42",
    "movielens_100k_seed_123": "ML-100K seed 123",
    "movielens_1m_seed_42": "ML-1M seed 42",
}
RUN_COLORS = {
    "movielens_100k_seed_42": "#0f766e",
    "movielens_100k_seed_123": "#14b8a6",
    "movielens_1m_seed_42": "#2563eb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the popularity association of the normalized head-tail direction."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    return parser.parse_args()


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, EPS)


def normalize_vector(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm <= EPS:
        raise ValueError("Cannot normalize a zero head-tail contrast")
    return value / norm


def safe_correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    x_valid = x[valid]
    y_valid = y[valid]
    if len(x_valid) < 3 or np.std(x_valid) <= EPS or np.std(y_valid) <= EPS:
        return float("nan")
    if method == "pearson":
        return float(stats.pearsonr(x_valid, y_valid).statistic)
    if method == "spearman":
        return float(stats.spearmanr(x_valid, y_valid).statistic)
    raise ValueError(f"Unknown correlation method: {method}")


def stratified_item_split(
    short_head: np.ndarray,
    long_tail: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fit_parts: list[np.ndarray] = []
    heldout_parts: list[np.ndarray] = []
    for group in (short_head, long_tail):
        shuffled = rng.permutation(group)
        n_heldout = max(1, int(round(HOLDOUT_RATIO * len(shuffled))))
        if n_heldout >= len(shuffled):
            raise ValueError("Popularity group is too small for an 80/20 item split")
        heldout_parts.append(shuffled[:n_heldout])
        fit_parts.append(shuffled[n_heldout:])
    return np.concatenate(fit_parts), np.concatenate(heldout_parts)


def center_within_groups(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    centered = np.empty_like(values, dtype=np.float64)
    for group in np.unique(groups):
        mask = groups == group
        centered[mask] = values[mask] - values[mask].mean()
    return centered


def permute_within_groups(
    values: np.ndarray, groups: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permuted = values.copy()
    for group in np.unique(groups):
        mask = np.flatnonzero(groups == group)
        permuted[mask] = rng.permutation(values[mask])
    return permuted


def correlation_rows(
    coordinates: dict[str, np.ndarray],
    target: np.ndarray,
    groups: np.ndarray,
    target_kind: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scopes = {
        "global": np.ones(len(target), dtype=bool),
        "short_head": groups == "short_head",
        "long_tail": groups == "long_tail",
    }
    for coordinate_name, coordinate in coordinates.items():
        for scope, mask in scopes.items():
            rows.append(
                {
                    "coordinate": coordinate_name,
                    "scope": scope,
                    "target_kind": target_kind,
                    "n_items": int(mask.sum()),
                    "pearson": safe_correlation(
                        coordinate[mask], target[mask], "pearson"
                    ),
                    "spearman": safe_correlation(
                        coordinate[mask], target[mask], "spearman"
                    ),
                }
            )

        centered_coordinate = center_within_groups(coordinate, groups)
        centered_target = center_within_groups(target, groups)
        rows.append(
            {
                "coordinate": coordinate_name,
                "scope": "within_group",
                "target_kind": target_kind,
                "n_items": len(target),
                "pearson": safe_correlation(
                    centered_coordinate, centered_target, "pearson"
                ),
                "spearman": safe_correlation(
                    centered_coordinate, centered_target, "spearman"
                ),
            }
        )
    return rows


def prepare_run(run: dict[str, object]) -> dict[str, object]:
    checkpoint_path, train_path, test_path = run_paths(run)
    for path in (checkpoint_path, train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(path)

    train, _, _, raw_items = load_split(train_path, test_path)
    item_counts = torch.bincount(
        torch.as_tensor(train["iidx"].to_numpy(copy=True), dtype=torch.long),
        minlength=len(raw_items),
    ).float()
    if torch.any(item_counts <= 0):
        raise ValueError(f"{run['run_id']} contains items without train interactions")
    short_head, long_tail = compute_head_tail(item_counts, 0.8)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    embeddings = state["item_embedding.weight"][:-1].double().numpy()
    if len(embeddings) != len(raw_items):
        raise ValueError(f"Item mapping mismatch for {run['run_id']}")
    unit_embeddings = normalize_rows(embeddings)
    target = np.log(item_counts.double().numpy())

    group_labels = np.empty(len(raw_items), dtype=object)
    group_labels[short_head.numpy()] = "short_head"
    group_labels[long_tail.numpy()] = "long_tail"
    if any(label is None for label in group_labels):
        raise AssertionError("Every item must belong to one popularity group")

    return {
        "checkpoint_path": checkpoint_path,
        "train_path": train_path,
        "test_path": test_path,
        "embeddings": embeddings,
        "unit_embeddings": unit_embeddings,
        "target": target,
        "group_labels": group_labels.astype(str),
        "short_head": short_head.numpy(),
        "long_tail": long_tail.numpy(),
        "n_items": len(raw_items),
    }


def fit_direction(
    unit_embeddings: np.ndarray, fit_indices: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    fit_groups = groups[fit_indices]
    head_centroid = unit_embeddings[fit_indices[fit_groups == "short_head"]].mean(
        axis=0
    )
    tail_centroid = unit_embeddings[fit_indices[fit_groups == "long_tail"]].mean(axis=0)
    return normalize_vector(head_centroid - tail_centroid)


def summarize_correlations(repeats: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "run_id", "seed", "coordinate", "scope", "target_kind"]
    rows: list[dict[str, object]] = []
    for key, data in repeats.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["n_repeats"] = len(data)
        row["n_items_mean"] = float(data["n_items"].mean())
        for metric in ("pearson", "spearman"):
            values = data[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
            row[f"{metric}_q025"] = float(np.quantile(values, 0.025))
            row[f"{metric}_q975"] = float(np.quantile(values, 0.975))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def summarize_stability(stability: pd.DataFrame) -> pd.DataFrame:
    return (
        stability.groupby(["dataset", "run_id", "seed"], as_index=False)
        .agg(
            n_repeats=("repeat", "size"),
            n_items=("n_items", "first"),
            n_short_head=("n_short_head", "first"),
            n_long_tail=("n_long_tail", "first"),
            direction_cosine_mean=("direction_cosine_to_full", "mean"),
            direction_cosine_std=("direction_cosine_to_full", "std"),
            direction_cosine_min=("direction_cosine_to_full", "min"),
        )
        .sort_values(["dataset", "seed"])
    )


def plot_correlations(summary: pd.DataFrame, figures: Path) -> Path:
    observed = summary[summary["target_kind"].eq("observed")]
    scopes = ["global", "short_head", "long_tail"]
    x = np.arange(len(scopes), dtype=float)
    width = 0.23
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    for row_index, coordinate in enumerate(("raw", "angular")):
        for column_index, metric in enumerate(("pearson", "spearman")):
            ax = axes[row_index, column_index]
            for offset, run_id in enumerate(RUN_LABELS):
                data = (
                    observed[
                        observed["coordinate"].eq(coordinate)
                        & observed["run_id"].eq(run_id)
                    ]
                    .set_index("scope")
                    .reindex(scopes)
                )
                mean = data[f"{metric}_mean"].to_numpy(dtype=float)
                std = data[f"{metric}_std"].to_numpy(dtype=float)
                ax.bar(
                    x + (offset - 1) * width,
                    mean,
                    width=width,
                    yerr=std,
                    capsize=3,
                    color=RUN_COLORS[run_id],
                    label=RUN_LABELS[run_id],
                )
            ax.axhline(0.0, color="#334155", linewidth=1)
            ax.set_ylim(0.0, 1.05)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25)
            ax.set_title(
                f"{COORDINATE_LABELS[coordinate]} - {metric.title()}", fontweight="bold"
            )
            if column_index == 0:
                ax.set_ylabel("held-out correlation")
            if row_index == 1:
                ax.set_xticks(x, [SCOPE_LABELS[scope] for scope in scopes])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        frameon=True,
    )
    fig.suptitle(
        "Popularity association on items excluded from the centroids",
        fontsize=19,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.95,
        "Direction fitted on 80% of items; correlations evaluated on a disjoint 20%; mean +/- std over 30 stratified splits.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    path = figures / "heldout_popularity_correlations.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_permutation_control(summary: pd.DataFrame, figures: Path) -> Path:
    within = summary[summary["scope"].eq("within_group")].copy()
    run_ids = list(RUN_LABELS)
    x = np.arange(len(run_ids), dtype=float)
    width = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    styles = [
        ("raw", "observed", "#0f766e", "Original: real popularity"),
        ("raw", "permuted_within_group", "#99f6e4", "Original: shuffled popularity"),
        ("angular", "observed", "#2563eb", "Angular: real popularity"),
        ("angular", "permuted_within_group", "#bfdbfe", "Angular: shuffled popularity"),
    ]
    for ax, metric in zip(axes, ("pearson", "spearman")):
        for index, (coordinate, target_kind, color, label) in enumerate(styles):
            data = (
                within[
                    within["coordinate"].eq(coordinate)
                    & within["target_kind"].eq(target_kind)
                ]
                .set_index("run_id")
                .reindex(run_ids)
            )
            positions = x + (index - 1.5) * width
            ax.bar(
                positions,
                data[f"{metric}_mean"],
                width,
                yerr=data[f"{metric}_std"],
                color=color,
                capsize=3,
                label=label,
            )
        ax.axhline(0.0, color="#334155", linewidth=1)
        ax.set_title(f"Group averages removed - {metric.title()}", fontweight="bold")
        ax.set_xticks(x, [RUN_LABELS[run_id] for run_id in run_ids], rotation=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("held-out correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.87),
        frameon=True,
    )
    fig.suptitle(
        "Real popularity versus shuffled popularity",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.94,
        "Popularity is permuted separately inside short-head and long-tail, preserving the between-group difference.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.77))
    path = figures / "within_group_permutation_control.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def validate_outputs(
    repeats: pd.DataFrame, stability: pd.DataFrame, n_repeats: int
) -> None:
    expected_per_run = n_repeats * 2 * 4 * 2
    counts = repeats.groupby("run_id").size()
    if not counts.eq(expected_per_run).all():
        raise AssertionError(f"Unexpected correlation row counts: {counts.to_dict()}")
    if repeats[["pearson", "spearman"]].isna().any().any():
        raise AssertionError("Correlation outputs contain NaN values")
    if not stability.groupby("run_id").size().eq(n_repeats).all():
        raise AssertionError("Direction stability output has missing repeats")
    if not stability["direction_cosine_to_full"].between(-1.0, 1.0).all():
        raise AssertionError("Invalid direction cosine")


def main() -> None:
    args = parse_args()
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures = cleanup_static_figures(args.out_dir)

    repeat_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []
    full_rows: list[dict[str, object]] = []

    for run in RANDOM_HOLDOUT_RUNS:
        data = prepare_run(run)
        embeddings = data["embeddings"]
        unit_embeddings = data["unit_embeddings"]
        target = data["target"]
        groups = data["group_labels"]
        short_head = data["short_head"]
        long_tail = data["long_tail"]
        all_indices = np.arange(int(data["n_items"]))
        full_direction = fit_direction(unit_embeddings, all_indices, groups)
        full_coordinates = {
            "raw": embeddings @ full_direction,
            "angular": unit_embeddings @ full_direction,
        }
        for row in correlation_rows(full_coordinates, target, groups, "observed"):
            full_rows.append(
                {
                    "dataset": run["dataset"],
                    "run_id": run["run_id"],
                    "seed": run["seed"],
                    **row,
                }
            )

        for repeat in range(args.repeats):
            split_seed = int(run["seed"]) * 100_000 + 10_000 + repeat
            fit_indices, heldout_indices = stratified_item_split(
                short_head, long_tail, split_seed
            )
            if np.intersect1d(fit_indices, heldout_indices).size:
                raise AssertionError("Fit and held-out item sets overlap")
            if len(fit_indices) + len(heldout_indices) != int(data["n_items"]):
                raise AssertionError("Item split does not cover the catalog")

            direction = fit_direction(unit_embeddings, fit_indices, groups)
            heldout_groups = groups[heldout_indices]
            heldout_target = target[heldout_indices]
            coordinates = {
                "raw": embeddings[heldout_indices] @ direction,
                "angular": unit_embeddings[heldout_indices] @ direction,
            }
            permuted_target = permute_within_groups(
                heldout_target,
                heldout_groups,
                seed=split_seed + 50_000_000,
            )
            for target_kind, current_target in (
                ("observed", heldout_target),
                ("permuted_within_group", permuted_target),
            ):
                for row in correlation_rows(
                    coordinates, current_target, heldout_groups, target_kind
                ):
                    repeat_rows.append(
                        {
                            "dataset": run["dataset"],
                            "run_id": run["run_id"],
                            "seed": run["seed"],
                            "repeat": repeat,
                            "split_seed": split_seed,
                            **row,
                        }
                    )

            stability_rows.append(
                {
                    "dataset": run["dataset"],
                    "run_id": run["run_id"],
                    "seed": run["seed"],
                    "repeat": repeat,
                    "split_seed": split_seed,
                    "n_items": int(data["n_items"]),
                    "n_short_head": len(short_head),
                    "n_long_tail": len(long_tail),
                    "n_fit": len(fit_indices),
                    "n_heldout": len(heldout_indices),
                    "n_heldout_short_head": int(np.sum(heldout_groups == "short_head")),
                    "n_heldout_long_tail": int(np.sum(heldout_groups == "long_tail")),
                    "direction_cosine_to_full": float(
                        np.dot(direction, full_direction)
                    ),
                }
            )

    repeats = pd.DataFrame(repeat_rows)
    stability = pd.DataFrame(stability_rows)
    full_catalog = pd.DataFrame(full_rows)
    validate_outputs(repeats, stability, args.repeats)
    summary = summarize_correlations(repeats)
    stability_summary = summarize_stability(stability)

    repeats.to_csv(args.out_dir / "correlation_repeats.tsv", sep="\t", index=False)
    summary.to_csv(args.out_dir / "correlation_summary.tsv", sep="\t", index=False)
    stability.to_csv(
        args.out_dir / "direction_stability_repeats.tsv", sep="\t", index=False
    )
    stability_summary.to_csv(
        args.out_dir / "direction_stability_summary.tsv", sep="\t", index=False
    )
    full_catalog.to_csv(
        args.out_dir / "full_catalog_correlations.tsv", sep="\t", index=False
    )
    plot_correlations(summary, figures)
    plot_permutation_control(summary, figures)

    metadata = {
        "purpose": "Test whether b generalizes beyond the items used to estimate the head and tail centroids.",
        "direction": "unit-normalized difference between centroids of row-normalized short-head and long-tail item embeddings",
        "target": "natural logarithm of train interaction count",
        "partition": "cumulative_80 computed from train interactions only",
        "item_split": {
            "fit_ratio": 1.0 - HOLDOUT_RATIO,
            "heldout_ratio": HOLDOUT_RATIO,
            "stratified_by": "short_head versus long_tail",
            "repeats": args.repeats,
        },
        "coordinates": {
            "raw": "q_i^T b; coordinate used by exact attenuation",
            "angular": "normalize(q_i)^T b; norm-controlled diagnostic",
        },
        "scopes": {
            "global": "all held-out items",
            "short_head": "held-out short-head items only",
            "long_tail": "held-out long-tail items only",
            "within_group": "coordinate and target centered by held-out group mean before correlation",
        },
        "null_control": "permute log-popularity separately within held-out short-head and long-tail",
        "uncertainty": "standard deviation and empirical 2.5/97.5 percentiles over overlapping repeated item splits; not training-seed uncertainty",
        "runs": RANDOM_HOLDOUT_RUNS,
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    observed = summary[summary["target_kind"].eq("observed")]
    print(observed.to_string(index=False))
    print("\nDirection stability\n", stability_summary.to_string(index=False))


if __name__ == "__main__":
    main()
