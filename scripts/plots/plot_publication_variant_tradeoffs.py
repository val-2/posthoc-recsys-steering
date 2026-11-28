#!/usr/bin/env python3
"""Descriptive eight-method curves on the 45 frozen final BPR/LightGCN runs.

Reuse the publication transforms and sparse metrics, not older BPR checkpoints.
The validation-selected evidence remains untouched. See the experiment README.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.common.report_paths import REPORT_IMAGES
from scripts.plots import plot_posthoc_six_methods as six
from scripts.steering import run_publication_study as study
from scripts.analysis.analyze_margin_matched_movement import replicas

old = study.old
OUT = study.OUT / "variant_tradeoffs"
METHODS = (
    "residual",
    "residual_t2",
    "residual_k500",
    "magnitude",
    "global_gate",
    "robust",
    "margin05",
    "history_pop",
)
ALPHAS = (0.0, *study.ALPHAS)
SEEDS = {42, 123, 2026, 7, 99}
FIGURE_GROUPS = (
    ("amazon_video_games_2014_5core", "temporal", "bpr"),
    ("amazon_video_games_2014_5core", "temporal", "lightgcn"),
    ("lastfm", "provided_test_random_validation", "bpr"),
    ("lastfm", "provided_test_random_validation", "lightgcn"),
    ("movielens_100k", "global_temporal", "bpr"),
    ("movielens_100k", "temporal", "bpr"),
    ("movielens_100k", "temporal", "lightgcn"),
    ("movielens_1m", "temporal", "bpr"),
    ("movielens_1m", "temporal", "lightgcn"),
)
VERSION = 1
LABELS = {
    "residual": "residual, 200 candidates",
    "residual_t2": "residual, double temperature",
    "residual_k500": "residual, 500 candidates",
    "magnitude": "magnitude contraction",
    "global_gate": "common multiplier (global gate)",
    "robust": "confidence-aware residual",
    "margin05": "margin protection",
    "history_pop": "history + popularity penalty",
}
COLORS = {
    "residual": "#7c3aed",
    "residual_t2": "#a21caf",
    "residual_k500": "#2563eb",
    "magnitude": "#d97706",
    "global_gate": "#0f766e",
    "robust": "#64748b",
    "margin05": "#1e293b",
    "history_pop": "#c43c59",
}
DATASETS = {
    "movielens_100k": "MovieLens 100K",
    "movielens_1m": "MovieLens 1M",
    "amazon_video_games_2014_5core": "Amazon Video Games 2014 5-core",
    "lastfm": "LastFM",
}
SPLITS = {
    "temporal": "temporal-holdout per user",
    "global_temporal": "global temporal-holdout",
    "provided_test_random_validation": "provided test / random validation",
}


def frozen_history_penalty(selection: dict, grid: dict) -> dict:
    chosen = next(
        v for v in selection["configs"].values() if v["method"] == "history_pop"
    )
    fallback = bool(chosen.get("noop", False))
    if fallback:
        decision = next(
            v for v in selection["decisions"] if v["method"] == "history_pop"
        )
        chosen = grid[decision["best_nonzero"]]
    return {
        "gamma": float(chosen["gamma"]),
        "diagnostic_nonzero_fallback": fallback,
        "operational_noop_preserved": fallback,
        "test_used_for_parameter": False,
    }


def curve_configs(parameters: dict) -> dict:
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    for method in METHODS:
        for alpha in ALPHAS:
            spec = {"method": method, "alpha": alpha}
            if method == "history_pop":
                spec["gamma"] = parameters["gamma"]
            elif alpha == 0:
                # Zero radius also avoids divisions by alpha in the prox solver.
                spec["noop"] = True
            configs[f"{method}:{alpha:g}"] = spec
    return configs


def check_saved_rankings(
    ranks: dict, configs: dict, selection: dict, previous: Path
) -> int:
    verified = 0
    with np.load(previous / "test_recommendations.npz", allow_pickle=False) as saved:
        if not np.array_equal(ranks["baseline"], saved["baseline"]):
            raise ValueError("Baseline ranking differs from the frozen final run")
        for key, spec in selection["configs"].items():
            method = spec["method"]
            if method not in METHODS:
                continue
            if spec.get("noop", False):
                if not np.array_equal(saved[key], ranks["baseline"]):
                    raise ValueError("Saved no-op differs from baseline")
                verified += 1
                continue
            curve_key = f"{method}:{spec['alpha']:g}"
            curve_spec = configs[curve_key]
            if method == "history_pop" and curve_spec["gamma"] != spec["gamma"]:
                raise ValueError("History penalty differs from validation selection")
            if not np.array_equal(ranks[curve_key], saved[key]):
                raise ValueError(f"Selected ranking regression: {key}")
            verified += 1
    if verified != len(METHODS):
        raise ValueError("Incomplete replay of selected methods")
    return verified


def run_one(source: Path) -> pd.DataFrame:
    destination = OUT / "runs" / source.name
    destination.mkdir(parents=True, exist_ok=True)
    previous = study.OUT / "runs" / source.name
    selection = json.loads((previous / "selected.json").read_text())
    grid = json.loads((previous / "grid.json").read_text())
    sources = {
        name: old.digest(source / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    sources.update(
        {
            name: old.digest(previous / name)
            for name in (
                "selected.json",
                "grid.json",
                "validation_metrics.tsv",
                "test_metrics.tsv",
                "test_recommendations.npz",
            )
        }
    )
    code = {
        name: old.digest(script_path(name))
        for name in (
            Path(__file__).name,
            "run_publication_study.py",
            "run_posthoc_discovery.py",
        )
    }
    parameters = frozen_history_penalty(selection, grid)
    configs = curve_configs(parameters)
    identity = {
        "version": VERSION,
        "sources": sources,
        "code": code,
        "configs": configs,
    }
    complete = destination / "complete.json"
    if complete.exists():
        saved = json.loads(complete.read_text())
        if saved["identity"] != identity:
            raise ValueError(
                "Cached curves have different frozen sources or parameters"
            )
        return pd.read_csv(destination / "results.tsv", sep="\t")
    if selection["checkpoint_sha256"] != sources["checkpoint.pt"]:
        raise ValueError("Checkpoint differs from final validation selection")
    if selection["validation_sha256"] != sources["validation_metrics.tsv"]:
        raise ValueError("Validation data changed after selection")
    old.save_json(
        destination / "frozen_parameters.json",
        {
            **parameters,
            "kappa": selection["kappa"],
            "configs": configs,
            "identity": identity,
        },
    )
    start = time.monotonic()
    case = study.Case(source)
    case.make_context("test", selection["kappa"])
    with torch.no_grad():
        ranks, moves, times = study.recommend(
            case, configs, destination, "test", batch_size=256
        )
    replayed = check_saved_rankings(ranks, configs, selection, previous)
    target = pd.read_csv(source / "test.tsv", sep="\t")
    result, _ = study.evaluate_rankings(case, ranks, target, configs, moves, times)
    original = pd.read_csv(previous / "test_metrics.tsv", sep="\t")
    for cutoff in (10, 20):
        new_base = result[result.top_k.eq(cutoff) & result.method.eq("baseline")].iloc[
            0
        ]
        old_base = original[
            original.top_k.eq(cutoff) & original.method.eq("baseline")
        ].iloc[0]
        for metric in old.RELATIVE:
            if not np.isclose(
                new_base[metric], old_base[metric], rtol=1e-7, atol=1e-10
            ):
                raise ValueError(f"Baseline metric regression: {metric}")
    for name in ("dataset", "split", "model", "seed"):
        result[name] = case.manifest[name]
    result["epochs"] = case.manifest["epochs"]
    result["checkpoint_epoch"] = case.state["epoch"]
    result["run_id"] = source.name
    result["gamma"] = result.method.map(
        lambda m: parameters["gamma"] if m == "history_pop" else np.nan
    )
    result["history_penalty_fallback"] = parameters["diagnostic_nonzero_fallback"]
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result.to_csv(destination / "results.tsv", sep="\t", index=False)
    current = {
        name: old.digest(source / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    current.update(
        {
            name: old.digest(previous / name)
            for name in (
                "selected.json",
                "grid.json",
                "validation_metrics.tsv",
                "test_metrics.tsv",
                "test_recommendations.npz",
            )
        }
    )
    if current != sources:
        raise ValueError("Frozen inputs changed while computing curves")
    old.save_json(
        complete,
        {
            "identity": identity,
            "seconds": time.monotonic() - start,
            "selected_methods_replayed": replayed,
            "baseline_matches": True,
            "sources_unchanged": True,
            "no_seen_items": True,
            "no_duplicates": True,
            "test_curves_are_descriptive": True,
            "new_parameter_selection": False,
        },
    )
    print(
        "DONE",
        source.name,
        len(result),
        "rows",
        round(time.monotonic() - start, 1),
        "seconds",
        flush=True,
    )
    return result


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "split", "model", "top_k", "method", "alpha"]
    if data.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate curve point for a seed")
    for key, group in data.groupby(keys, sort=False):
        if set(group.seed) != SEEDS:
            raise ValueError(f"Curve point does not cover the same five seeds: {key}")
    columns = ["ndcg_binary_loss_pct", *old.RELATIVE.values(), "tail_recall_micro"]
    result = data.groupby(keys, as_index=False)[columns].mean()
    deviation = (
        data.groupby(keys, as_index=False)[columns]
        .std()
        .rename(columns={name: f"sd_{name}" for name in columns})
    )
    return result.merge(deviation, on=keys, validate="one_to_one")


def render_figures(data: pd.DataFrame) -> dict:
    targets = {}
    primary = data[data.top_k.eq(10) & data.method.isin(METHODS)]
    groups = list(primary.groupby(["dataset", "split", "model"], sort=True))
    if {key for key, _ in groups} != set(FIGURE_GROUPS):
        raise ValueError("Expected nine dataset/split/model groups")
    for (dataset, split, model), group in groups:
        if set(group.seed) != SEEDS or group.epochs.nunique() != 1:
            raise ValueError("Inconsistent seeds or epoch cap in figure")
        cap = int(group.epochs.iloc[0])
        title = f"{DATASETS[dataset]} - {model.upper()} - residual variants"
        subtitle = (
            f"{SPLITS[split]}; five training seeds; binary nDCG@10; intensity sweep"
        )
        target = six.plot_group(
            group,
            dataset,
            split,
            cap,
            methods=METHODS,
            output_dir=OUT,
            suffix=f"{model}_residual_variants",
            show_notes=False,
            title=title,
            subtitle=subtitle,
            labels=LABELS,
            colors=COLORS,
            legend_columns=4,
        )
        targets[dataset, split, model] = (
            REPORT_IMAGES / f"report-{target.name}"
        )
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Compute one named final replica, then exit")
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = replicas()
    if len(paths) != 45:
        raise ValueError("Expected all 45 frozen final replicas")
    if args.run:
        source = next(p for p in paths if p.name == args.run)
        run_one(source)
        return
    data = pd.concat(
        [
            pd.read_csv(OUT / "runs" / p.name / "results.tsv", sep="\t")
            if args.skip_compute
            else run_one(p)
            for p in paths
        ],
        ignore_index=True,
    )
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    summarize(data).to_csv(OUT / "grouped_curves.tsv", sep="\t", index=False)
    targets = render_figures(data)
    old.save_json(
        OUT / "figures.json",
        {
            "figures": [
                {"dataset": k[0], "split": k[1], "model": k[2], "path": str(v)}
                for k, v in targets.items()
            ],
            "runs": len(paths),
            "alphas": ALPHAS,
            "methods": METHODS,
            "test_curves_are_descriptive": True,
        },
    )
    print(
        "COMPLETE", len(data), "metric rows;", len(targets), "PNG figures", flush=True
    )


if __name__ == "__main__":
    main()
