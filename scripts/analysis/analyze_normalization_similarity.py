#!/usr/bin/env python3
"""Validate whether normalized and raw steering produce genuinely different effects.

The analysis reuses the existing normalization-control runs. It compares:
- additive directions and angular planes in embedding space;
- metric responses at the same control parameter;
- metric responses and top-10 lists at approximately equal nDCG loss.

No model is retrained and no file is written inside the external WarpRec checkout.
"""

from __future__ import annotations

import argparse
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

from scripts.steering.item_steering_mvp import (  # noqa: E402
    compute_angular_plane,
    compute_head_tail,
    load_split,
    normalize_rows,
    normalize_vector,
)
from scripts.common.thesis_recsys_common import RANDOM_HOLDOUT_RUNS, run_paths, slug  # noqa: E402

SOURCE_DIR = ROOT / "experiments/steering/normalization_controls"
OUT_DIR = ROOT / "experiments/steering/normalization_similarity"
METRICS = [
    "aplt_gain_pct",
    "coverage_gain_pct",
    "arp_reduction_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
]
METRIC_LABELS = {
    "aplt_gain_pct": "APLT gain",
    "coverage_gain_pct": "Coverage gain",
    "arp_reduction_pct": "ARP reduction",
    "gini_reduction_pct": "Gini reduction",
    "popreo_reduction_pct": "PopREO reduction",
}
METHODS = {
    "additive": {
        "normalized": "tail_only_additive_norm_preserve",
        "raw": "tail_only_additive",
        "control": "alpha",
    },
    "angular": {
        "normalized": "tail_only_angular_relative",
        "raw": "tail_only_angular_relative_raw",
        "control": "degree",
    },
}
LOSS_TARGETS = (1.0, 2.0, 3.0, 4.0, 5.0)
MAX_TARGET_DISTANCE = 0.75
MAX_PAIR_LOSS_GAP = 0.50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze normalized versus raw steering."
    )
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def method_control(row: pd.Series) -> tuple[str, float]:
    transform = str(row.get("transform", ""))
    angular = str(row.get("angular_transform", ""))
    if transform in {METHODS["additive"]["normalized"], METHODS["additive"]["raw"]}:
        return transform, float(row["alpha"])
    if angular in {METHODS["angular"]["normalized"], METHODS["angular"]["raw"]}:
        return angular, float(row["degree"])
    raise ValueError(
        f"Unsupported steering row: transform={transform}, angular={angular}"
    )


def load_run_summaries(source_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run in RANDOM_HOLDOUT_RUNS:
        path = source_dir / "runs" / str(run["run_id"]) / "summary.tsv"
        frame = pd.read_csv(path, sep="\t")
        controls = frame.apply(method_control, axis=1, result_type="expand")
        frame["method"] = controls[0]
        frame["control_value"] = controls[1]
        frame["dataset"] = str(run["dataset"])
        frame["seed"] = int(run["seed"])
        frame["run_id"] = str(run["run_id"])
        frame["split"] = str(run["split"])
        frame["ratio"] = float(run["ratio"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def validate_source_results(results: pd.DataFrame) -> None:
    metric_columns = ["nDCG", "Recall", "APLT", "ARP", "ItemCoverage", "Gini", "PopREO"]
    expected_counts = {
        METHODS["additive"]["normalized"]: 25,
        METHODS["additive"]["raw"]: 25,
        METHODS["angular"]["normalized"]: 23,
        METHODS["angular"]["raw"]: 23,
    }
    for run_id, run_data in results.groupby("run_id"):
        counts = run_data["method"].value_counts().to_dict()
        if counts != expected_counts:
            raise AssertionError(f"Unexpected control grid for {run_id}: {counts}")
        if run_data.duplicated(["method", "control_value"]).any():
            raise AssertionError(f"Duplicate method/control rows in {run_id}")
        zero_rows = run_data[run_data["control_value"].eq(0.0)]
        baseline = zero_rows.iloc[0]
        for _, row in zero_rows.iterrows():
            for metric in metric_columns:
                if abs(float(row[metric]) - float(baseline[metric])) > 1e-9:
                    raise AssertionError(
                        f"Zero-control sanity check failed: {run_id}, {metric}"
                    )
            for relative in ["ndcg_loss_pct", *METRICS]:
                if abs(float(row[relative])) > 1e-9:
                    raise AssertionError(
                        f"Non-zero relative baseline: {run_id}, {relative}"
                    )


def compute_geometry() -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for run in RANDOM_HOLDOUT_RUNS:
        checkpoint_path, train_path, test_path = run_paths(run)
        train, _, _, raw_items = load_split(train_path, test_path)
        item_counts = torch.bincount(
            torch.as_tensor(train["iidx"].to_numpy(copy=True), dtype=torch.long),
            minlength=len(raw_items),
        ).float()
        short_head, long_tail = compute_head_tail(item_counts, 0.8)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        item_embeddings = checkpoint["state_dict"]["item_embedding.weight"][:-1].float()
        normalized_items = normalize_rows(item_embeddings)

        raw_contrast = item_embeddings[short_head].mean(0) - item_embeddings[
            long_tail
        ].mean(0)
        normalized_contrast = normalized_items[short_head].mean(0) - normalized_items[
            long_tail
        ].mean(0)
        raw_unit = normalize_vector(raw_contrast)
        normalized_unit = normalize_vector(normalized_contrast)

        normalized_plane = compute_angular_plane(
            item_embeddings,
            short_head,
            long_tail,
            "item_pca_residual",
            normalize_items=True,
        )
        raw_plane = compute_angular_plane(
            item_embeddings,
            short_head,
            long_tail,
            "item_pca_residual",
            normalize_items=False,
        )
        basis_normalized = torch.stack(
            [normalized_plane["b1"], normalized_plane["b2"]], dim=1
        )
        basis_raw = torch.stack([raw_plane["b1"], raw_plane["b2"]], dim=1)
        singular_values = torch.linalg.svdvals(basis_normalized.T @ basis_raw).clamp(
            0.0, 1.0
        )
        principal_angles = torch.rad2deg(torch.acos(singular_values)).sort().values
        projector_distance = torch.linalg.matrix_norm(
            basis_normalized @ basis_normalized.T - basis_raw @ basis_raw.T
        ).item()

        rows.append(
            {
                "dataset": str(run["dataset"]),
                "seed": int(run["seed"]),
                "run_id": str(run["run_id"]),
                "n_items": int(item_embeddings.shape[0]),
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                "raw_centroid_contrast_norm": float(raw_contrast.norm()),
                "normalized_centroid_contrast_norm": float(normalized_contrast.norm()),
                "additive_direction_cosine": float(
                    torch.dot(raw_unit, normalized_unit)
                ),
                "angular_b1_cosine": float(
                    torch.dot(normalized_plane["b1"], raw_plane["b1"])
                ),
                "angular_b2_abs_cosine": abs(
                    float(torch.dot(normalized_plane["b2"], raw_plane["b2"]))
                ),
                "plane_principal_angle_min_deg": float(principal_angles[0]),
                "plane_principal_angle_max_deg": float(principal_angles[-1]),
                "plane_projector_frobenius_distance": projector_distance,
            }
        )
    return pd.DataFrame(rows)


def pair_same_parameter(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    value_columns = ["ndcg_loss_pct", *METRICS]
    keys = ["dataset", "seed", "run_id", "split", "ratio", "control_value"]
    for family, spec in METHODS.items():
        normalized = results[results["method"].eq(spec["normalized"])][
            keys + value_columns
        ].copy()
        raw = results[results["method"].eq(spec["raw"])][keys + value_columns].copy()
        paired = normalized.merge(
            raw, on=keys, suffixes=("_normalized", "_raw"), validate="one_to_one"
        )
        paired["family"] = family
        paired["control_type"] = str(spec["control"])
        paired["control_sign"] = np.sign(paired["control_value"]).astype(int)
        paired["loss_gap_pp"] = (
            paired["ndcg_loss_pct_normalized"] - paired["ndcg_loss_pct_raw"]
        )
        for metric in METRICS:
            paired[f"{metric}_difference_pp"] = (
                paired[f"{metric}_normalized"] - paired[f"{metric}_raw"]
            )
            paired[f"{metric}_absolute_difference_pp"] = paired[
                f"{metric}_difference_pp"
            ].abs()
        rows.append(paired)
    return pd.concat(rows, ignore_index=True, sort=False)


def nearest_row(data: pd.DataFrame, target_loss: float) -> pd.Series | None:
    if data.empty:
        return None
    distances = (data["ndcg_loss_pct"] - target_loss).abs()
    index = distances.idxmin()
    if float(distances.loc[index]) > MAX_TARGET_DISTANCE:
        return None
    return data.loc[index]


def pair_equal_loss(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for (dataset, seed, run_id), run_data in results.groupby(
        ["dataset", "seed", "run_id"]
    ):
        for family, spec in METHODS.items():
            for sign in (-1, 1):
                normalized = run_data[
                    run_data["method"].eq(spec["normalized"])
                    & (np.sign(run_data["control_value"]) == sign)
                    & run_data["ndcg_loss_pct"].between(0.0, 5.0)
                ]
                raw = run_data[
                    run_data["method"].eq(spec["raw"])
                    & (np.sign(run_data["control_value"]) == sign)
                    & run_data["ndcg_loss_pct"].between(0.0, 5.0)
                ]
                for target in LOSS_TARGETS:
                    norm_row = nearest_row(normalized, target)
                    raw_row = nearest_row(raw, target)
                    if norm_row is None or raw_row is None:
                        continue
                    loss_gap = abs(
                        float(norm_row["ndcg_loss_pct"] - raw_row["ndcg_loss_pct"])
                    )
                    if loss_gap > MAX_PAIR_LOSS_GAP:
                        continue
                    row: dict[str, float | int | str] = {
                        "dataset": str(dataset),
                        "seed": int(seed),
                        "run_id": str(run_id),
                        "family": family,
                        "control_sign": sign,
                        "target_ndcg_loss_pct": target,
                        "normalized_control": float(norm_row["control_value"]),
                        "raw_control": float(raw_row["control_value"]),
                        "normalized_ndcg_loss_pct": float(norm_row["ndcg_loss_pct"]),
                        "raw_ndcg_loss_pct": float(raw_row["ndcg_loss_pct"]),
                        "loss_gap_pp": loss_gap,
                    }
                    for metric in METRICS:
                        row[f"{metric}_normalized"] = float(norm_row[metric])
                        row[f"{metric}_raw"] = float(raw_row[metric])
                        row[f"{metric}_difference_pp"] = float(
                            norm_row[metric] - raw_row[metric]
                        )
                        row[f"{metric}_absolute_difference_pp"] = abs(
                            float(norm_row[metric] - raw_row[metric])
                        )
                    rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(
        ["run_id", "family", "control_sign", "normalized_control", "raw_control"]
    )


def load_recommendations(path: Path) -> pd.DataFrame:
    columns = [
        "transform",
        "angular_transform",
        "alpha",
        "degree",
        "user_id",
        "item_id",
    ]
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=columns,
        dtype={
            "transform": "string",
            "angular_transform": "string",
            "alpha": "float64",
            "degree": "float64",
            "user_id": "int64",
            "item_id": "int64",
        },
        low_memory=False,
    )
    additive = frame["transform"].isin(
        [METHODS["additive"]["normalized"], METHODS["additive"]["raw"]]
    )
    angular = frame["angular_transform"].isin(
        [METHODS["angular"]["normalized"], METHODS["angular"]["raw"]]
    )
    frame = frame[additive | angular].copy()
    additive = frame["transform"].isin(
        [METHODS["additive"]["normalized"], METHODS["additive"]["raw"]]
    )
    frame["method"] = np.where(additive, frame["transform"], frame["angular_transform"])
    frame["control_value"] = np.where(
        frame["method"].str.startswith("tail_only_additive"),
        frame["alpha"],
        frame["degree"],
    ).astype(float)
    frame["user_id"] = pd.to_numeric(frame["user_id"], downcast="integer")
    frame["item_id"] = pd.to_numeric(frame["item_id"], downcast="integer")
    return frame[["method", "control_value", "user_id", "item_id"]]


def mean_topk_overlap(
    recommendations: pd.DataFrame,
    method_a: str,
    control_a: float,
    method_b: str,
    control_b: float,
) -> tuple[float, float, int]:
    left = recommendations[
        recommendations["method"].eq(method_a)
        & recommendations["control_value"].eq(control_a)
    ][["user_id", "item_id"]]
    right = recommendations[
        recommendations["method"].eq(method_b)
        & recommendations["control_value"].eq(control_b)
    ][["user_id", "item_id"]]
    n_users = int(min(left["user_id"].nunique(), right["user_id"].nunique()))
    if n_users == 0:
        return float("nan"), float("nan"), 0
    shared = (
        left.merge(right, on=["user_id", "item_id"], how="inner")
        .groupby("user_id")
        .size()
    )
    intersections = shared.reindex(
        pd.Index(left["user_id"].unique()), fill_value=0
    ).astype(float)
    intersection_at_10 = float((intersections / 10.0).mean())
    jaccard_at_10 = float((intersections / (20.0 - intersections)).mean())
    return intersection_at_10, jaccard_at_10, n_users


def compute_overlaps(
    source_dir: Path, same_parameter: pd.DataFrame, equal_loss: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for run in RANDOM_HOLDOUT_RUNS:
        run_id = str(run["run_id"])
        recommendations = load_recommendations(
            source_dir / "runs" / run_id / "recommendations.tsv"
        )
        recommendation_counts = recommendations.groupby(
            ["method", "control_value"]
        ).size()
        expected_recommendations = recommendations["user_id"].nunique() * 10
        if not recommendation_counts.eq(expected_recommendations).all():
            raise AssertionError(f"Incomplete top-10 recommendation lists in {run_id}")
        same_run = same_parameter[
            same_parameter["run_id"].eq(run_id)
            & same_parameter["control_value"].ne(0.0)
            & same_parameter["ndcg_loss_pct_normalized"].between(0.0, 5.0)
            & same_parameter["ndcg_loss_pct_raw"].between(0.0, 5.0)
        ]
        for _, pair in same_run.iterrows():
            spec = METHODS[str(pair["family"])]
            overlap, jaccard, n_users = mean_topk_overlap(
                recommendations,
                str(spec["normalized"]),
                float(pair["control_value"]),
                str(spec["raw"]),
                float(pair["control_value"]),
            )
            rows.append(
                {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "comparison": "same_parameter",
                    "family": str(pair["family"]),
                    "control_sign": int(pair["control_sign"]),
                    "normalized_control": float(pair["control_value"]),
                    "raw_control": float(pair["control_value"]),
                    "target_ndcg_loss_pct": np.nan,
                    "loss_gap_pp": abs(float(pair["loss_gap_pp"])),
                    "intersection_at_10": overlap,
                    "jaccard_at_10": jaccard,
                    "n_users": n_users,
                }
            )
        equal_run = equal_loss[equal_loss["run_id"].eq(run_id)]
        for _, pair in equal_run.iterrows():
            spec = METHODS[str(pair["family"])]
            overlap, jaccard, n_users = mean_topk_overlap(
                recommendations,
                str(spec["normalized"]),
                float(pair["normalized_control"]),
                str(spec["raw"]),
                float(pair["raw_control"]),
            )
            rows.append(
                {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "comparison": "matched_ndcg_loss",
                    "family": str(pair["family"]),
                    "control_sign": int(pair["control_sign"]),
                    "normalized_control": float(pair["normalized_control"]),
                    "raw_control": float(pair["raw_control"]),
                    "target_ndcg_loss_pct": float(pair["target_ndcg_loss_pct"]),
                    "loss_gap_pp": float(pair["loss_gap_pp"]),
                    "intersection_at_10": overlap,
                    "jaccard_at_10": jaccard,
                    "n_users": n_users,
                }
            )
        del recommendations
    return pd.DataFrame(rows)


def aggregate_with_seed_stats(
    data: pd.DataFrame, group_columns: list[str], values: Iterable[str]
) -> pd.DataFrame:
    """Average repeated curve points within seed, then compute statistics across seeds."""
    values = list(values)
    per_seed = (
        data.groupby([*group_columns, "seed"], dropna=False)[values]
        .mean()
        .reset_index()
    )
    grouped = per_seed.groupby(group_columns, dropna=False)
    aggregate = grouped[values].agg(["mean", "std"])
    aggregate.columns = [f"{column}_{stat}" for column, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    seed_counts = grouped["seed"].nunique().reset_index(name="n_seeds")
    return aggregate.merge(
        seed_counts, on=group_columns, how="left", validate="one_to_one"
    )


def plot_geometry(geometry: pd.DataFrame, figures_dir: Path) -> Path:
    plot_data = geometry.copy()
    plot_data["label"] = plot_data.apply(
        lambda row: f"{row['dataset']}\nseed {int(row['seed'])}", axis=1
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    cosine_columns = ["additive_direction_cosine", "angular_b2_abs_cosine"]
    cosine_long = plot_data.melt(
        id_vars="label",
        value_vars=cosine_columns,
        var_name="measure",
        value_name="cosine",
    )
    cosine_long["measure"] = cosine_long["measure"].map(
        {
            "additive_direction_cosine": "additive direction",
            "angular_b2_abs_cosine": "angular second axis",
        }
    )
    sns.barplot(data=cosine_long, x="label", y="cosine", hue="measure", ax=axes[0])
    axes[0].set_ylim(0.9, 1.001)
    axes[0].set_title("Directional similarity")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("absolute cosine similarity")
    axes[0].legend(title="")

    sns.barplot(
        data=plot_data,
        x="label",
        y="plane_principal_angle_max_deg",
        color="#2563eb",
        ax=axes[1],
    )
    axes[1].set_title("Angular-plane difference")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("largest principal angle (degrees)")
    for ax in axes:
        ax.grid(axis="y", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Normalized vs raw: geometry", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = figures_dir / "normalized_raw_geometry.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_response_comparison(
    results: pd.DataFrame, dataset: str, figures_dir: Path
) -> Path:
    data = results[results["dataset"].eq(dataset)].copy()
    group_columns = ["method", "control_value"]
    aggregate = (
        data.groupby(group_columns)[["ndcg_loss_pct", *METRICS]].mean().reset_index()
    )
    fig, axes = plt.subplots(
        2, len(METRICS), figsize=(24, 8.5), sharex=False, sharey="col"
    )
    family_colors = {"normalized": "#0f766e", "raw": "#2563eb"}
    for row_index, (family, spec) in enumerate(METHODS.items()):
        for column_index, metric in enumerate(METRICS):
            ax = axes[row_index, column_index]
            for variant in ("normalized", "raw"):
                method_data = aggregate[aggregate["method"].eq(spec[variant])]
                for sign, linestyle in ((-1, ":"), (1, "-")):
                    branch = method_data[
                        np.sign(method_data["control_value"]) == sign
                    ].sort_values("control_value")
                    branch = pd.concat(
                        [method_data[method_data["control_value"].eq(0.0)], branch],
                        ignore_index=True,
                    ).sort_values("control_value")
                    branch = branch[branch["ndcg_loss_pct"].between(-1.0, 6.0)]
                    if branch.empty:
                        continue
                    ax.plot(
                        branch["ndcg_loss_pct"],
                        branch[metric],
                        color=family_colors[variant],
                        linestyle=linestyle,
                        linewidth=2.0,
                        marker="o",
                        markersize=3.5,
                        label=f"{variant}, {'positive' if sign > 0 else 'negative'}",
                    )
            ax.axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.1)
            ax.axhline(0.0, color="#9ca3af", linewidth=0.9)
            ax.set_xlim(-1.0, 6.0)
            ax.set_title(METRIC_LABELS[metric])
            ax.set_xlabel("nDCG@10 loss (%)")
            if column_index == 0:
                ax.set_ylabel(f"{family}\nchange from baseline (%)")
            ax.grid(color="#e5e7eb", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.945),
        frameon=False,
    )
    seed_text = "mean over 2 seeds" if data["seed"].nunique() > 1 else "single seed"
    fig.suptitle(
        f"{dataset} - normalized vs raw response",
        fontsize=19,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.955,
        f"random_holdout, ratio=0.1; {seed_text}.",
        ha="center",
        color="#6b7280",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    path = figures_dir / f"{slug(dataset)}_normalized_raw_response.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_overlap(overlaps: pd.DataFrame, figures_dir: Path) -> Path:
    summary = aggregate_with_seed_stats(
        overlaps,
        ["dataset", "family", "comparison"],
        ["intersection_at_10"],
    )
    summary["top10_overlap_pct"] = summary["intersection_at_10_mean"] * 100.0
    summary["comparison_label"] = summary["comparison"].map(
        {"same_parameter": "same parameter", "matched_ndcg_loss": "matched nDCG loss"}
    )
    labels = [
        "movielens_100k\nadditive",
        "movielens_100k\nangular",
        "movielens_1m\nadditive",
        "movielens_1m\nangular",
    ]
    pairs = [
        ("movielens_100k", "additive"),
        ("movielens_100k", "angular"),
        ("movielens_1m", "additive"),
        ("movielens_1m", "angular"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    x = np.arange(len(labels))
    width = 0.36
    colors = {"matched nDCG loss": "#4f6f9f", "same parameter": "#cc845c"}
    for offset, comparison in zip((-width / 2, width / 2), colors, strict=True):
        values = []
        errors = []
        for dataset, family in pairs:
            row = summary[
                summary["dataset"].eq(dataset)
                & summary["family"].eq(family)
                & summary["comparison_label"].eq(comparison)
            ].iloc[0]
            values.append(float(row["top10_overlap_pct"]))
            std = float(row["intersection_at_10_std"] * 100.0)
            errors.append(0.0 if np.isnan(std) else std)
        ax.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=4,
            color=colors[comparison],
            label=comparison,
        )
    ax.set_ylim(0, 102)
    ax.set_xticks(x, labels)
    ax.set_xlabel("")
    ax.set_ylabel("mean shared items in top-10 (%)")
    ax.set_title(
        "Normalized vs raw: recommendation overlap", fontsize=17, fontweight="bold"
    )
    ax.legend(title="")
    ax.grid(axis="y", color="#e5e7eb")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = figures_dir / "normalized_raw_top10_overlap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary(
    out_dir: Path,
    geometry: pd.DataFrame,
    same_parameter: pd.DataFrame,
    equal_loss: pd.DataFrame,
    overlaps: pd.DataFrame,
) -> None:
    geometry_aggregate = aggregate_with_seed_stats(
        geometry,
        ["dataset"],
        [
            "raw_centroid_contrast_norm",
            "normalized_centroid_contrast_norm",
            "additive_direction_cosine",
            "angular_b2_abs_cosine",
            "plane_principal_angle_max_deg",
            "plane_projector_frobenius_distance",
        ],
    )
    same_useful = same_parameter[
        same_parameter["control_value"].ne(0.0)
        & same_parameter["ndcg_loss_pct_normalized"].between(0.0, 5.0)
        & same_parameter["ndcg_loss_pct_raw"].between(0.0, 5.0)
    ].copy()
    same_values = ["loss_gap_pp", *[f"{metric}_difference_pp" for metric in METRICS]]
    same_values.extend(f"{metric}_absolute_difference_pp" for metric in METRICS)
    same_aggregate = aggregate_with_seed_stats(
        same_useful, ["dataset", "family", "control_sign"], same_values
    )
    equal_values = ["loss_gap_pp", *[f"{metric}_difference_pp" for metric in METRICS]]
    equal_values.extend(f"{metric}_absolute_difference_pp" for metric in METRICS)
    equal_aggregate = aggregate_with_seed_stats(
        equal_loss, ["dataset", "family", "control_sign"], equal_values
    )
    overlap_aggregate = aggregate_with_seed_stats(
        overlaps,
        ["dataset", "family", "comparison", "control_sign"],
        ["intersection_at_10", "jaccard_at_10", "loss_gap_pp"],
    )
    geometry_aggregate.to_csv(out_dir / "geometry_summary.tsv", sep="\t", index=False)
    same_aggregate.to_csv(out_dir / "same_parameter_summary.tsv", sep="\t", index=False)
    equal_aggregate.to_csv(
        out_dir / "matched_ndcg_loss_summary.tsv", sep="\t", index=False
    )
    overlap_aggregate.to_csv(
        out_dir / "top10_overlap_summary.tsv", sep="\t", index=False
    )

    lines = [
        "# Normalized vs raw validation",
        "This analysis reuses the existing BPR checkpoints, random-holdout splits and steering outputs. No retraining is performed.",
        "## Comparisons",
        "- Geometry: additive direction cosine, angular-axis cosine and principal angles between angular planes.",
        "- Same parameter: raw and normalized variants use the same alpha or degree.",
        f"- Matched nDCG loss: nearest observed configurations around targets {LOSS_TARGETS}, with pairwise loss gap at most {MAX_PAIR_LOSS_GAP:.2f} percentage points.",
        "- Ranking: mean intersection@10 and Jaccard@10 across users.",
        "## Output files",
        "- `geometry_per_run.tsv` and `geometry_summary.tsv`.",
        "- `same_parameter_pairs.tsv` and `same_parameter_summary.tsv`.",
        "- `matched_ndcg_loss_pairs.tsv` and `matched_ndcg_loss_summary.tsv`.",
        "- `top10_overlap_pairs.tsv` and `top10_overlap_summary.tsv`.",
        "- PNG figures under `figures/`.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_outputs(
    geometry: pd.DataFrame, same_parameter: pd.DataFrame, equal_loss: pd.DataFrame
) -> None:
    if len(geometry) != len(RANDOM_HOLDOUT_RUNS):
        raise AssertionError("Geometry output must contain one row per run.")
    if not (geometry["additive_direction_cosine"].between(-1.0, 1.0)).all():
        raise AssertionError("Invalid additive cosine similarity.")
    if not (geometry["angular_b2_abs_cosine"].between(0.0, 1.0)).all():
        raise AssertionError("Invalid angular-axis cosine similarity.")
    if same_parameter.empty or equal_loss.empty:
        raise AssertionError(
            "Expected both same-parameter and matched-loss comparisons."
        )
    if float(equal_loss["loss_gap_pp"].max()) > MAX_PAIR_LOSS_GAP + 1e-9:
        raise AssertionError("Matched-loss tolerance was violated.")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path in figures_dir.glob("*.png"):
        path.unlink()

    results = load_run_summaries(args.source_dir)
    validate_source_results(results)
    geometry = compute_geometry()
    same_parameter = pair_same_parameter(results)
    equal_loss = pair_equal_loss(results)
    validate_outputs(geometry, same_parameter, equal_loss)

    geometry.to_csv(args.out_dir / "geometry_per_run.tsv", sep="\t", index=False)
    same_parameter.to_csv(
        args.out_dir / "same_parameter_pairs.tsv", sep="\t", index=False
    )
    equal_loss.to_csv(
        args.out_dir / "matched_ndcg_loss_pairs.tsv", sep="\t", index=False
    )

    overlaps = compute_overlaps(args.source_dir, same_parameter, equal_loss)
    overlaps.to_csv(args.out_dir / "top10_overlap_pairs.tsv", sep="\t", index=False)
    write_summary(args.out_dir, geometry, same_parameter, equal_loss, overlaps)

    sns.set_theme(style="whitegrid")
    plot_geometry(geometry, figures_dir)
    for dataset in sorted(results["dataset"].unique()):
        plot_response_comparison(results, str(dataset), figures_dir)
    plot_overlap(overlaps, figures_dir)
    print(f"Wrote normalization similarity analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
