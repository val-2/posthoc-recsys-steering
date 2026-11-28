#!/usr/bin/env python3
"""Descriptive competitor curves on the original paired, max-100 BPR runs.

Reuse publication transformations/evaluation and six-method plotting. See
experiments/steering/posthoc_competitor_tradeoffs/README.md for parameter paths.
No test-based selection or replacement of historical results is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.plots import plot_posthoc_six_methods as six
from scripts.steering import run_publication_study as publication

old = publication.old
OUT = old.ROOT / "experiments/steering/posthoc_competitor_tradeoffs"
METHODS = ("profile_euclidean", "rocchio", "reform", "magnitude", "global_gate")
CASES = (
    ("movielens_100k", "temporal", (42, 123)),
    ("movielens_1m", "temporal", (42, 123)),
    ("movielens_1m", "random", (42, 123)),
    ("amazon_video_games_2014_5core", "temporal", (42,)),
)
ROCCHIO_ALPHA = (0.0, *old.ALPHAS, 1.6)
REFORM_ALPHA = tuple(sorted({0.0, *old.ALPHAS, 0.5, 1.0, 2.0}))
VERSION = 1


def fixed_parameters(validation):
    """Choose one nuisance coefficient per family, on validation only."""
    nuisance_grid = {
        k: v
        for k, v in publication.configs_grid().items()
        if v["method"] in ("baseline", "rocchio", "reform")
    }
    selected, _ = publication.select(validation, nuisance_grid)
    result = {}
    for method, parameter in (("rocchio", "gamma"), ("reform", "beta")):
        spec = next(v for v in selected.values() if v["method"] == method)
        fallback = bool(spec.get("noop", False))
        if fallback:
            rows = validation[(validation.method == method) & (validation.top_k == 10)]
            winner = rows.sort_values(
                ["nDCG_binary", "APLT", "ItemCoverage", "alpha"],
                ascending=[False, False, False, True],
            ).iloc[0]
            spec = publication.configs_grid()[winner["config"]]
        result[method] = {
            parameter: float(spec[parameter]),
            "diagnostic_nonzero_fallback": fallback,
        }
    return result


def curve_configs(parameters, include_residual):
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    methods = (
        ("magnitude", "global_gate", "residual")
        if include_residual
        else ("magnitude", "global_gate")
    )
    for method in methods:
        for alpha in old.ALPHAS:
            configs[f"{method}:{alpha:g}"] = {"method": method, "alpha": alpha}
    for method, grid, coefficient in (
        ("rocchio", ROCCHIO_ALPHA, "gamma"),
        ("reform", REFORM_ALPHA, "beta"),
    ):
        for alpha in grid:
            configs[f"{method}:{alpha:g}"] = {
                "method": method,
                "alpha": alpha,
                coefficient: parameters[method][coefficient],
            }
    return configs


def validation_parameters(case, destination):
    kappa = case.make_context("validation")
    previous = publication.OUT / "runs" / case.path.name
    if (previous / "complete.json").exists():
        manifest = json.loads((previous / "manifest.json").read_text())
        if manifest["sources"] != case.hashes:
            raise ValueError("Publication validation cache has different sources")
        validation = pd.read_csv(previous / "validation_metrics.tsv", sep="\t")
    else:
        configs = {
            k: v
            for k, v in publication.configs_grid().items()
            if v["method"] in ("baseline", "rocchio", "reform")
        }
        with torch.no_grad():
            ranks, moves, times = publication.recommend(
                case, configs, destination, "validation", batch_size=128
            )
        validation, _ = publication.evaluate_rankings(
            case,
            ranks,
            pd.read_csv(case.path / "validation.tsv", sep="\t"),
            configs,
            moves,
            times,
        )
    parameters = fixed_parameters(validation)
    validation.to_csv(destination / "validation_metrics.tsv", sep="\t", index=False)
    old.save_json(
        destination / "frozen_parameters.json",
        {
            "parameters": parameters,
            "kappa": kappa,
            "test_used": False,
            "validation_sha256": old.digest(destination / "validation_metrics.tsv"),
        },
    )
    return parameters, kappa


def run_one(directory):
    destination = OUT / "runs" / directory.name
    destination.mkdir(parents=True, exist_ok=True)
    inputs = {
        name: old.digest(directory / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    code = {
        name: old.digest(script_path(name))
        for name in (
            Path(__file__).name,
            "run_publication_study.py",
            "run_posthoc_discovery.py",
        )
    }
    historical = six.OUT / "runs" / directory.name / "results.tsv"
    sources = {
        "inputs": inputs,
        "code": code,
        "historical_curve": old.digest(historical) if historical.exists() else None,
    }
    result_path = destination / "results.tsv"
    if (destination / "complete.json").exists():
        saved = json.loads((destination / "complete.json").read_text())
        if saved["sources"] != sources or saved["version"] != VERSION:
            raise ValueError("Saved competitor curves have different sources")
        return pd.read_csv(result_path, sep="\t")
    case = publication.Case(directory)
    if case.manifest["objective"] != "paired" or case.manifest["epochs"] != 100:
        raise ValueError("Only original paired max-100 BPR checkpoints are permitted")
    parameters, kappa = validation_parameters(case, destination)
    configs = curve_configs(parameters, include_residual=not historical.exists())
    old.save_json(destination / "curve_configs.json", configs)
    case.make_context("test", kappa)
    with torch.no_grad():
        ranks, moves, times = publication.recommend(
            case, configs, destination, "test", batch_size=128
        )
    result, _ = publication.evaluate_rankings(
        case,
        ranks,
        pd.read_csv(directory / "test.tsv", sep="\t"),
        configs,
        moves,
        times,
    )
    result = result[result.top_k == 10].copy()
    baseline = result[result.method == "baseline"].iloc[0]
    if historical.exists():
        preserved = pd.read_csv(historical, sep="\t")
        preserved = preserved[preserved.method == "profile_euclidean"].copy()
        original_base = preserved[preserved.alpha == 0].iloc[0]
        for metric in old.RELATIVE:
            if not np.isclose(
                baseline[metric], original_base[metric], atol=1e-10, rtol=1e-7
            ):
                raise ValueError(f"Baseline mismatch: {metric}")
        result = pd.concat([result, preserved], ignore_index=True)
    else:
        result.loc[result.method == "residual", "method"] = "profile_euclidean"
        zero = baseline.to_dict()
        zero["method"] = "profile_euclidean"
        result = pd.concat([result, pd.DataFrame([zero])], ignore_index=True)
    for method in ("magnitude", "global_gate"):
        zero = baseline.to_dict()
        zero["method"] = method
        result = pd.concat([result, pd.DataFrame([zero])], ignore_index=True)
    result = result[result.method.isin(METHODS)].copy()
    result["run_id"] = directory.name
    for key in ("dataset", "split", "seed", "epochs"):
        result[key] = case.manifest[key]
    result["checkpoint_epoch"] = case.state["epoch"]
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result.to_csv(result_path, sep="\t", index=False)
    np.savez_compressed(destination / "test_recommendations.npz", **ranks)
    gate = float(case.ctx["gate"].mean())
    old.save_json(
        destination / "complete.json",
        {
            "version": VERSION,
            "sources": sources,
            "parameters": parameters,
            "global_multiplier_test": gate,
            "kappa": kappa,
            "historical_residual_preserved": historical.exists(),
            "no_seen_items": True,
            "no_duplicates": True,
            "checkpoint_unchanged": old.digest(directory / "checkpoint.pt")
            == inputs["checkpoint.pt"],
        },
    )
    print("DONE", directory.name, len(result), "curve points", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = []
    for dataset, split, seeds in CASES:
        for seed in seeds:
            directory = old.OUT / f"{dataset}_{split}_split20261006_seed{seed}_paired"
            if args.skip_compute:
                data.append(
                    pd.read_csv(OUT / "runs" / directory.name / "results.tsv", sep="\t")
                )
            else:
                data.append(run_one(directory))
    data = pd.concat(data, ignore_index=True)
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    six.LABELS.update(
        {
            "rocchio": "Rocchio adapted",
            "reform": "REFORM adapted",
            "magnitude": "magnitude contraction",
            "global_gate": "common multiplier (global gate)",
        }
    )
    six.COLORS.update(
        {
            "rocchio": "#db2777",
            "reform": "#2563eb",
            "magnitude": "#d97706",
            "global_gate": "#0f766e",
        }
    )
    for dataset, split, _ in CASES:
        print(
            six.plot_group(
                data,
                dataset,
                split,
                100,
                methods=METHODS,
                output_dir=OUT,
                suffix="competitor_methods",
                show_notes=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
