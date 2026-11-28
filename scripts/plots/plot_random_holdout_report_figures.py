#!/usr/bin/env python3
"""Generate report figures for MovieLens random-holdout steering runs.

This script reads the multi-seed validation aggregate produced for the thesis
robustness check and exports the same Matplotlib figure types used in the first
MovieLens 100K temporal-holdout report section. It intentionally keeps only the
two most interpretable methods: tail-only additive steering and
base angular steering (`tail_only_angular_relative`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.plots import plot_steering_comparison as comparison

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AGGREGATE = (
    ROOT / "experiments/steering/multiseed_validation/aggregate_summary.tsv"
)
DEFAULT_OUT_DIR = ROOT / "experiments/steering/random_holdout_report_plots"

DATASET_TITLES = {
    "movielens_100k": "MovieLens 100K random holdout",
    "movielens_1m": "MovieLens 1M random holdout",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot random-holdout report figures from aggregate steering runs."
    )
    parser.add_argument("--aggregate-summary", type=Path, default=DEFAULT_AGGREGATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["movielens_100k", "movielens_1m"],
        choices=sorted(DATASET_TITLES),
    )
    return parser.parse_args()


def strip_mean_suffix(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    rename = {
        column: column.removesuffix("_mean")
        for column in frame.columns
        if column.endswith("_mean")
    }
    return frame.rename(columns=rename)


def load_group(
    aggregate: pd.DataFrame, dataset: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    group = aggregate.loc[
        aggregate["dataset"].eq(dataset)
        & aggregate["test_splitting_strategy"].eq("random_holdout")
        & aggregate["test_splitting_ratio"].eq(0.1)
        & aggregate["method"].isin(["tail_only_additive", "tail_only_angular_relative"])
    ].copy()
    if group.empty:
        raise ValueError(f"No random-holdout aggregate rows found for {dataset}")

    group = strip_mean_suffix(group)
    group["control"] = group["control_value"].astype(float)

    additive = group.loc[group["method"].eq("tail_only_additive")].copy()
    additive["method"] = "additive"
    additive["alpha"] = additive["control"]
    additive["control_label"] = additive["control"].map(
        lambda value: f"alpha={value:+.2f}"
    )

    angular = group.loc[group["method"].eq("tail_only_angular_relative")].copy()
    angular["method"] = "angular"
    angular["degree"] = angular["control"]
    angular["control_label"] = angular["control"].map(lambda value: f"{value:+.0f} deg")

    baseline = additive.loc[additive["control"].eq(0.0)].head(1).copy()
    if baseline.empty:
        baseline = angular.loc[angular["control"].eq(0.0)].head(1).copy()
    baseline["method"] = "baseline"
    baseline["control"] = 0.0
    baseline["control_label"] = "BPR baseline"

    points = pd.concat([baseline, additive, angular], ignore_index=True, sort=False)
    selected = comparison.select_key_points(baseline, additive, angular)
    return points, selected, additive, angular


def plot_dataset(dataset: str, aggregate: pd.DataFrame, out_dir: Path) -> list[Path]:
    title = DATASET_TITLES[dataset]
    prefix = dataset.replace("movielens_", "ml") + "_random"
    points, selected, additive, angular = load_group(aggregate, dataset)
    paths = [
        out_dir / f"{prefix}_control_response_curves.png",
        out_dir / f"{prefix}_tradeoff_ndcg_loss_vs_aplt.png",
        out_dir / f"{prefix}_tradeoff_ndcg_loss_vs_coverage.png",
        out_dir / f"{prefix}_tradeoff_ndcg_loss_vs_popreo_reduction.png",
        out_dir / f"{prefix}_selected_configurations_heatmap.png",
    ]

    comparison.plot_control_curves(additive, angular, paths[0])
    comparison.plot_tradeoff(
        points,
        "APLT",
        "APLT@10",
        "Accuracy vs long-tail exposure",
        f"{title}, BPR, random holdout ratio 0.1.",
        paths[1],
    )
    comparison.plot_tradeoff(
        points,
        "ItemCoverage",
        "ItemCoverage@10",
        "Accuracy vs catalog coverage",
        f"{title}, BPR, random holdout ratio 0.1.",
        paths[2],
    )
    comparison.plot_tradeoff(
        points,
        "popreo_reduction_pct",
        "PopREO reduction (%)",
        "Accuracy vs popularity-exposure fairness",
        f"{title}, BPR, random holdout ratio 0.1.",
        paths[3],
    )
    comparison.plot_heatmap(selected, paths[4])
    return paths


def main() -> None:
    args = parse_args()
    comparison.configure_matplotlib()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    aggregate = pd.read_csv(args.aggregate_summary, sep="\t")

    written: list[Path] = []
    for dataset in args.datasets:
        written.extend(plot_dataset(dataset, aggregate, args.out_dir))

    print(f"Wrote random-holdout report plots to {args.out_dir}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
