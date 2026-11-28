#!/usr/bin/env python3
"""Extend the six-method report comparison to frozen temporal LightGCN runs.

Reuse the existing item transforms and evaluator. Check the residual against
the previously evaluated publication curves; do not train or select on test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.plots import plot_posthoc_six_methods as six
from scripts.steering import run_publication_study as study
from scripts.analysis.analyze_margin_matched_movement import replicas

OUT = study.OUT / "report_view" / "lightgcn_six_methods"
REUSED_SOURCE = study.OUT / "variant_tradeoffs" / "all_results.tsv"
DATASETS = ("movielens_100k", "movielens_1m", "amazon_video_games_2014_5core")
SEEDS = {42, 123, 2026, 7, 99}
LEGEND_ORDER = (
    "axis_original",
    "axis_attenuation_norm_preserve",
    "axis_matched",
    "covariance_aware",
    "additive_normalized",
    "profile_euclidean",
)


def sources() -> list[Path]:
    result = []
    for path in replicas():
        meta = json.loads((path / "manifest.json").read_text())
        if meta.get("model") == "lightgcn" and meta["dataset"] in DATASETS:
            if meta["split"] != "temporal" or meta["epochs"] != 300:
                raise ValueError("Expected the frozen temporal LightGCN series, max300")
            result.append(path)
    if len(result) != 15:
        raise ValueError("Expected three LightGCN datasets with five training seeds")
    return result


def check_residual(data: pd.DataFrame, previous: pd.DataFrame) -> float:
    current = data[data.method.eq("profile_euclidean")]
    previous = previous[
        previous.method.eq("residual")
        & previous.top_k.eq(10)
        & previous.run_id.isin(current.run_id)
    ]
    keys = ["run_id", "alpha", "top_k"]
    metrics = [
        *six.discovery.RELATIVE,
        "nDCG",
        "Recall",
        "HitRate",
        "ShannonEntropy",
        "ndcg_binary_loss_pct",
        *six.discovery.RELATIVE.values(),
    ]
    joined = current.merge(
        previous,
        on=keys,
        how="outer",
        suffixes=("_new", "_old"),
        indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Incomplete replay of the previous residual curve")
    maximum = 0.0
    for metric in metrics:
        new, old = joined[f"{metric}_new"], joined[f"{metric}_old"]
        if not np.allclose(new, old, rtol=1e-7, atol=1e-10, equal_nan=True):
            raise ValueError(f"Residual curve differs from the saved results: {metric}")
        maximum = max(maximum, float((new - old).abs().max()))
    return maximum


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "split", "model", "top_k", "method", "alpha"]
    if data.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate point for one seed")
    for dataset in DATASETS:
        group = data[data.dataset.eq(dataset)]
        if set(group.seed) != SEEDS or set(group.method) != set(six.METHODS):
            raise ValueError("Incomplete dataset, seeds or methods")
        for method, grid in six.GRIDS.items():
            for seed in SEEDS:
                if set(
                    group[group.method.eq(method) & group.seed.eq(seed)].alpha
                ) != set(grid):
                    raise ValueError("Incomplete parameter sweep")
    if set(data.model) != {"lightgcn"} or set(data.split) != {"temporal"}:
        raise ValueError("Do not mix models or splits in a LightGCN figure")
    if set(data.top_k) != {10} or set(data.epochs) != {300}:
        raise ValueError("Unexpected cutoff or training cap")
    metrics = ["ndcg_binary_loss_pct", *six.discovery.RELATIVE.values()]
    if not np.allclose(data.ndcg_binary_loss_pct, -data.ndcg_gain_pct, atol=1e-10):
        raise ValueError("Loss and gain signs disagree")
    if not np.allclose(data.loc[data.alpha.eq(0), metrics], 0.0, atol=1e-10):
        raise ValueError("Zero intensity is not the baseline")
    grouped = data.groupby(keys, as_index=False)
    mean = grouped[metrics].mean()
    sd = grouped[metrics].std().rename(columns={m: f"sd_{m}" for m in metrics})
    return mean.merge(sd, on=keys, validate="one_to_one")


def render_figures(data: pd.DataFrame) -> list[dict]:
    figures = []
    display = {
        "movielens_100k": "MovieLens 100K",
        "movielens_1m": "MovieLens 1M",
        "amazon_video_games_2014_5core": "Amazon Video Games 2014 5-core",
    }
    for dataset in DATASETS:
        group = data[data.dataset.eq(dataset)]
        path = six.plot_group(
            group,
            dataset,
            "temporal",
            300,
            output_dir=OUT,
            suffix="lightgcn_six_methods",
            show_notes=False,
            title=f"{display[dataset]} - LightGCN - six post-hoc steering methods",
            subtitle="temporal-holdout per user; five training seeds; "
            "checkpoints selected within 300 epochs; binary nDCG",
            legend_order=LEGEND_ORDER,
        )
        figures.append(
            {
                "dataset": dataset,
                "model": "lightgcn",
                "split": "temporal",
                "epochs": 300,
                "seeds": sorted(SEEDS),
                "path": str(path),
            }
        )
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Compute one frozen LightGCN replica, then exit")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = sources()
    if args.run:
        paths = [next(path for path in paths if path.name == args.run)]
    previous_hash = six.discovery.digest(REUSED_SOURCE)
    previous = pd.read_csv(REUSED_SOURCE, sep="\t")
    frames = []
    errors = []
    for path in paths:
        frame = six.run_curve(
            path,
            output_dir=OUT,
            selection_dir=study.OUT / "runs" / path.name,
            ranking_batch_size=256,
        )
        errors.append(check_residual(frame, previous))
        frames.append(frame)
    if six.discovery.digest(REUSED_SOURCE) != previous_hash:
        raise ValueError("Existing residual curves changed during evaluation")
    if args.run:
        print("Verified residual replay:", max(errors), flush=True)
        return
    data = pd.concat(frames, ignore_index=True)
    summary = summarize(data)
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    summary.to_csv(OUT / "grouped_curves.tsv", sep="\t", index=False)
    figures = render_figures(data)
    six.discovery.save_json(
        OUT / "figures.json",
        {
            "figures": figures,
            "methods": six.METHODS,
            "grids": six.GRIDS,
            "runs": len(paths),
            "source_residual_sha256": previous_hash,
            "residual_max_abs_error": max(errors),
            "test_curves_are_descriptive": True,
            "new_training": False,
            "new_parameter_selection": False,
            "baseline_and_selected_residual_lists_replayed": True,
        },
    )
    print(
        "COMPLETE",
        len(data),
        "metric rows;",
        len(figures),
        "LightGCN PNG figures",
        flush=True,
    )


if __name__ == "__main__":
    main()
